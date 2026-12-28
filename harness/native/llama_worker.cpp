// An 8B LLM for the `worker` engine, on llama.cpp's library: EdgePace's request shape (246 tokens in, 16 out).
//
//   llama_worker MODEL.gguf PROMPT_TOKENS OUTPUT_TOKENS      (protocol: worker.h)
//
// llama-server cannot be paused inside a token. Here the evaluation callback asks for each
// layer's output, so llama.cpp waits for the GPU after every layer, in every arm; that is where
// a cap pauses. Output is greedy and ignores the end token, so every request does the same work.
#include <cstring>
#include <vector>

#include "llama.h"
#include "worker.h"

static Pacer pacer;
static double layer_bytes;

static bool on_node(ggml_tensor* t, bool ask, void*) {
  const bool layer = strncmp(t->name, "l_out", 5) == 0;
  if (ask) return layer;  // true: compute up to here, wait, and call again with ask = false
  pacer.spend(layer_bytes);
  return true;
}

// Prompts are cut from this text at different starting tokens.
static const char* TEXT =
    "The service robot enters the kitchen through the north door and stops beside the counter. "
    "Its cameras report a red kettle on the stove, two plates in the sink, and a folded towel on "
    "the edge of the table. A person is standing near the window with a phone in one hand. The "
    "floor is dry except for a small patch below the refrigerator, where a bottle has tipped over. "
    "The robot has been asked to clear the table, load the dishwasher and report anything unsafe. "
    "It must not reach across the stove while a burner is on. The battery is at sixty percent and "
    "the charging dock is in the hallway, twelve metres behind it. Earlier today the left gripper "
    "dropped a glass, so the operator limited its speed. A delivery is expected at noon, and the "
    "front door sensor has reported motion twice in the last ten minutes. The dog is asleep in the "
    "living room. The window is open and the wind has moved some papers from the table to the "
    "floor. The person says that the plates in the sink are clean and should go back in the "
    "cupboard on the left, and that the kettle is empty. Decide which object the robot should "
    "handle first, explain why in one sentence, and say which camera should keep watching the "
    "person while the arm is moving. ";

int main(int argc, char** argv) {
  if (argc != 4) return fprintf(stderr, "usage: llama_worker MODEL PROMPT OUTPUT\n"), 2;
  FILE* channel = claim_stdout();
  const int prompt = atoi(argv[2]), output = atoi(argv[3]);
  llama_backend_init();
  llama_model_params mp = llama_model_default_params();
  mp.n_gpu_layers = 999;
  llama_model* model = llama_model_load_from_file(argv[1], mp);
  if (!model) return 1;
  llama_context_params cp = llama_context_default_params();
  cp.n_ctx = 512;
  cp.n_batch = cp.n_ubatch = 512;
  cp.cb_eval = on_node;
  llama_context* ctx = llama_init_from_model(model, cp);
  if (!ctx) return 1;
  const llama_vocab* vocab = llama_model_get_vocab(model);
  const double weights = llama_model_size(model);
  layer_bytes = weights / llama_model_n_layer(model);

  std::string text = TEXT;
  text += TEXT;
  std::vector<llama_token> tokens(4096);
  const int n = llama_tokenize(vocab, text.c_str(), text.size(), tokens.data(), tokens.size(),
                               false, false);
  if (n < prompt + 160) return fprintf(stderr, "text gives only %d tokens\n", n), 1;

  llama_batch_ext* batch = llama_batch_ext_init(ctx);
  auto decode = [&](const llama_token* t, int count, int position) {
    llama_batch_ext_clear(batch);
    for (int i = 0; i < count; i++) {
      const int32_t index = llama_batch_ext_add_token(batch, 0, t[i]);
      const llama_pos p = position + i;
      llama_batch_ext_set_pos(batch, index, &p);
    }
    llama_batch_ext_set_output_logits(batch, count - 1, true);
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) throw std::string("decode failed");
    const float* logits = llama_get_logits_ith(ctx, -1);  // waits for the GPU
    int best = 0;
    for (int i = 1; i < llama_vocab_n_tokens(vocab); i++)
      if (logits[i] > logits[best]) best = i;
    return (llama_token)best;
  };

  auto run = [&](int input, double cap) {
    pacer.start(cap);
    const double t0 = now_s();
    llama_memory_clear(llama_get_memory(ctx), true);
    std::vector<llama_token> in(tokens.begin() + (input % 16) * 10,
                                tokens.begin() + (input % 16) * 10 + prompt);
    in[0] = llama_vocab_bos(vocab);
    llama_token next = decode(in.data(), prompt, 0);
    const double t1 = now_s();
    for (int i = 1; i < output; i++) next = decode(&next, 1, prompt + i - 1);
    char fields[256];
    snprintf(fields, sizeof fields,
             ", \"n_prompt_tokens\": %d, \"n_output_tokens\": %d, \"stages_ms\": {\"prompt\": %.3f"
             ", \"decode\": %.3f, \"paused\": %.3f}, \"declared_bytes\": %.0f",
             prompt, output, (t1 - t0) * 1e3, (now_s() - t1) * 1e3, pacer.paused_s * 1e3,
             pacer.bytes);
    return std::string(fields);
  };
  char description[128];
  llama_model_desc(model, description, sizeof description);
  char facts[512];
  snprintf(facts, sizeof facts,
           "\"engine\": \"llama.cpp\", \"model\": \"llama-3.1-8b-instruct\", \"quant\": \"%s\", "
           "\"weight_bytes\": %.0f",
           description, weights);
  return serve(channel, facts, 5, run);
}

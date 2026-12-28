# Draft, not sent: questions for the EdgePace authors

To: the corresponding author in the paper (arXiv 2610.37307)

Subject: Reproducing EdgePace's Thor workloads: four setup questions

Hello,

We are reproducing EdgePace's two foreground workloads on a Jetson AGX Thor, to study how deadline work on the CPU and the GPU interact through shared memory. The paper gives most of the setup. Could you help with these details?

1. Case 1 on Thor uses "four camera feeds with 30 decode streams". Are these 30 separate videos, or four videos decoded several times? Does a deadline miss mean that any one stream was late?
2. Which decoder did you use (software or NVDEC), on which cores, and at which clock settings? What were the codec, bitrate and keyframe interval of the OpenEQA clips?
3. In Case 2, which processing steps run on each RGB-D frame, and does MuJoCo render on the CPU or the GPU?
4. What were the no-LLM miss rates on Thor in both cases, and which quantization did the unmanaged Llama-3.1-8B run use?

If you can share the workload code, that would answer most of this.

Thank you,
[name]

# Space experiment plan for November 23, 2026

Use this plan for the space experiments on the Jetson Thor. Work from the `deadline-harness` branch. Use the [GitHub issues](https://github.com/pulak999/latency-bound-inf/issues) for acceptance checks and [AGENTS.md](../AGENTS.md) for issue writing.

Run the steps **in order**, with one active work package and one experiment on the Thor at a time. If another agent takes over, give it the commit, commands, results path, and next unfinished step. Planned tenants and co-runners run together within their experiment.

## Choose the run length after the rate

For a result cell, let T be the time between scheduled input frames and N the number of measured input frames. Decide the offered rate (1/T) first. Then choose N using the observation time the experiment needs at that rate. Sixty frames is a candidate. Record T, N, the deadline D, and the reason for the run length in the cell plan. Count warm-up frames separately. Count scheduled inputs when reporting misses, including overwritten frames. For comparisons, record whether the cells share a frame count or an observation time. Keep repeated runs identifiable. A short smoke test or profiling capture can use its own length.

## Experiment names and predictions

Use the names in [the experiment tracker](https://github.com/pu9ak/latency-bound-inf/issues/20). Name what changes and what you measure. Keep the old IDs in saved runs so existing commands still find them. The **December 7 results report** (P4, Main results & ablations) includes the main results, an ablation, a failure or boundary case, and repeats or uncertainty. The **GPU sharing comparison demo** supplies the Frameglass evidence for that report.

For **Input period and deadline misses on one tenant**, vary the time between scheduled inputs (T). Record the answer deadline (D) and its time origin for every run. At a fixed D, shorter T increases the offered load and can increase waiting and overwrites. Where an answer is due before the next input, use D = T and label that series: shortening T also tightens the deadline. Test the expected increase in misses with actual runs at each T. Report late answers and unanswered frames over all scheduled frames by tenant and repeat. Check the observed trend on an independent repeat.

For **GPU partition size and frame time**, Pulak fills the prediction table in [the experiment issue](https://github.com/pu9ak/latency-bound-inf/issues/14) or a dated run sheet before viewing the independent repeats. Record the reference run, boot, verified SM count, statistic, units, predicted frame and engine times, and reason. Show measured minus predicted for each repeat. Keep the inverse-SM reference curve separately identified.

## Execution order

1. **Integrate and verify the run path (#3).** Inspect the branch differences and open the saved November 19 pilot. Reuse the existing controller, MPS support, and visualizer. Run a short Stack A cell on the integrated branch. Match the capture to its log and open it in the viewer. Link the commit, command, and result in #3 before closing it.
2. **Produce the first space results for P3 (November 25).** Choose the rate and N before each result series. Run **Neighbour load and deadline misses** first, then the planned **Tenant count and deadline misses** subset with two and five tenants. Run **Input period and deadline misses on one tenant** if time permits. Check GPU load before starting planned tenants, pin and record the clock, and record the power mode. Regenerate the P3 figure and Table I from the raw records. Label the 12-frame pilot separately.
3. **Verify logging (#8, #16).** Follow an answered frame and an overwritten frame through the logs and the report. Alternate runs with each measurement source off and on. Use #9 and #15 for profiling overhead and feeder lateness. Investigate outliers and record any unresolved effect on the measurements. Save the verified timing settings. Revisit affected P3 results if verification changes their interpretation.
4. **Measure power and performance (#10).** Compare matched runs at two power modes. Verify restoration after success, failure, and interruption. Report clock, frame time, misses, board power, and energy. If no frame has an answer, report total energy and mark energy per answered frame as unavailable.
5. **Measure GPU partition size and frame time (#13, #14).** Verify the partition setting with the owner of #13. Sweep 20, 10, 6, and 4 SMs with one tenant. At 6 SMs, vary neighbor load. Compare the busy partitioned and time-sliced runs. Repeat the cells and save separate profiling captures. Report the observed difference alongside run-to-run variation.
6. **Verify the visualizer with the saved GPU sharing captures (#17).** Open two captures, select a frame, and compare the same kernel and input shape. Show the deadline, kernel times, assigned SM count, and one memory comparison. Label the source and scope of the metric. Save the demo links with the GPU partition results. This completes the GPU sharing comparison demo when it passes. The final demo and full memory view remain on the roadmap.
7. **Finish the results report and reconcile the trackers (December 7).** Use the results to select the ablation and boundary case. **Flash attention and deadline misses** is a candidate ablation. Repeat the relevant cells. Include **Compute load versus memory load and frame time** and the applicable power comparisons in the schedule. Confirm ownership of #12 and #19 before counting their output. After the #16 logging checks pass, review #20, update its run-length rule to reflect T and N, move **Neighbour activity and L2 misses** to Part 2, and keep the approved main claim. Defer Stack B (#6) until after the space work.

## Code and evidence for closure

### Sorcar workflow checkpoints for the December 7 results report

Trial both checkpoints on one completed GPU partition comparison. Use the saved experiment
records and profile captures. Review the output before it goes into an issue or
paper. Record the time spent preparing and reviewing each output.

- [ ] **Run planning and reproduction (#16).** Draft a run sheet with the
  tested commit, config cells, commands, baseline, cadence, deadline, scheduled
  frame count, warm-up, repeats, and device settings. After the run, add the
  settings recorded by the device and the paths to the raw records. Verify that
  another lab member can use the sheet to reproduce the report from the saved
  records and identify the commands needed to repeat the run.
- [ ] **Results explanation (#17).** Use the existing reporter to quantify the
  change in latency and deadline misses. Compare matched frames in the saved
  profiles to investigate the slowdown. Link each claim to a record or capture.
  Identify hypotheses that need another measurement.

Record the two checkpoint outcomes when reconciling the experiment tracker (#20).

### Evidence for individual issues

Keep each change focused on one issue. Preserve existing run readers and test the normal controller and report paths. Save each run in its own directory with the commit, configuration, input sequence, clock, power mode, and partition settings. Keep interrupted runs identifiable. For each closure, link the change, reproduction command, raw results, and a figure or table that answers the issue. State which tenants were measured.

Use the [issue closure rule](../AGENTS.md#issue-closure) and the [results comment template](../.github/issue-results-comment.md) for each closure decision.

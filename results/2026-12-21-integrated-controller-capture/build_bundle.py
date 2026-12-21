"""Build a viewer bundle from the same controller run and a PID-scoped trace copy."""
import argparse
import csv
import hashlib
import json
import shutil
import sqlite3
import subprocess
import os
from pathlib import Path


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as file:
        for block in iter(lambda: file.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def union(intervals):
    total, previous = 0, None
    for a, b in sorted(intervals):
        if previous is None or a > previous:
            total += b-a
        else:
            total += max(0, b-previous)
        previous = max(previous or b, b)
    return total


def table_exists(db, name):
    return db.execute('select count(*) from sqlite_master where type="table" and name=?', (name,)).fetchone()[0] == 1


def context_slices(db):
    if not table_exists(db, 'GPU_CONTEXT_SWITCH_EVENTS'):
        return None, []
    restored, closed = {}, []
    for tag, context, pid, timestamp in db.execute('''select tag,contextId,globalPid,timestamp
        from GPU_CONTEXT_SWITCH_EVENTS where gpuId=0 order by timestamp,seqNo'''):
        key = (pid, context)
        if tag == 8:  # ENUM_GPU_CTX_SWITCH: restore start
            restored[key] = timestamp
        elif tag == 7 and key in restored:  # save end
            closed.append((restored.pop(key), timestamp, (pid >> 24) & 0xFFFFFF))
    return closed, [dict(pid=(pid >> 24) & 0xFFFFFF, context=context, start_ns=start)
                    for (pid, context), start in restored.items()]


def intersections(first, second):
    return [(max(a,c), min(b,d)) for a,b in first for c,d in second if max(a,c) < min(b,d)]


def audit(db, events, records):
    base = db.execute('select systemClockNs from TARGET_INFO_SESSION_START_TIME').fetchone()[0]
    markers = {}
    for a, b, text in db.execute('''select n.start,n.end,coalesce(n.text,s.value)
        from NVTX_EVENTS n left join StringIds s on s.id=n.textId where n.end is not null'''):
        if text and text.startswith('frameglass frame '):
            key = int(text.removeprefix('frameglass frame '))
            if key in markers:
                raise RuntimeError('Duplicate frame marker; association is ambiguous')
            markers[key] = (a, b)
    calls = {r['req_id']: r for r in events['requests']}
    sent = {r['req_id']: r for r in records if r['t_send'] is not None}
    overwritten = {r['req_id'] for r in records if r['outcome'] == 'overwritten'}
    if set(markers) != set(calls) or set(calls) != set(sent) or set(markers) & overwritten:
        raise RuntimeError('Controller submissions and marker identities disagree')
    lower, upper = [], []
    for ident, (a, b) in markers.items():
        call = calls[ident]
        lower += [a-call['push_after_ns'], b-call['pop_after_ns']]
        upper += [a-call['push_before_ns'], b-call['pop_before_ns']]
    lo, hi = max(lower), min(upper)
    if not lo <= -base <= hi:
        raise RuntimeError('The independent NVTX brackets do not validate the session clock map')
    pid = events['engine_pid']
    slices, open_contexts = context_slices(db)
    gpu = {}
    for table in ('CUPTI_ACTIVITY_KIND_KERNEL', 'CUPTI_ACTIVITY_KIND_MEMCPY', 'CUPTI_ACTIVITY_KIND_MEMSET'):
        if table_exists(db, table):
            gpu[table] = db.execute(f'select start,end,correlationId from {table} where ((globalPid >> 24) & 16777215)=? order by start', (pid,)).fetchall()
        else:
            gpu[table] = []
    rows, issues = [], []
    for ident, (a, b) in sorted(markers.items()):
        r, call = sent[ident], calls[ident]
        selected, crossing = {}, 0
        for table, values in gpu.items():
            selected[table] = []
            for start, end, corr in values:
                if end <= a or start >= b:
                    continue
                crossing += int(start < a or end > b)
                selected[table].append((max(a, start), min(b, end)))
        kernels = selected['CUPTI_ACTIVITY_KIND_KERNEL']
        copies = selected['CUPTI_ACTIVITY_KIND_MEMCPY']+selected['CUPTI_ACTIVITY_KIND_MEMSET']
        joint = union(kernels+copies)
        target_slices = [(max(a,start),min(b,end)) for start,end,owner in (slices or [])
                         if owner == pid and max(a,start) < min(b,end)]
        other_slices = [(max(a,start),min(b,end)) for start,end,owner in (slices or [])
                        if owner != pid and max(a,start) < min(b,end)]
        if not kernels:
            issues.append(dict(req_id=ident, problem='no target kernels in submitted request'))
        engine_ready = r.get('t_engine_ready')
        all_ends = [end for values in selected.values() for _, end in values]
        completion_margin = None
        if engine_ready is not None and all_ends:
            completion_margin = round(engine_ready*1e9)-(max(all_ends)+base)
            if completion_margin < -max(1000, hi-lo):
                issues.append(dict(req_id=ident, problem='engine ready precedes traced target completion', margin_ns=completion_margin))
        usable = r.get('t_usable')
        end = usable if usable is not None else r.get('t_last_token')
        row = dict(
            req_id=ident, input_id=r['tile_id'], outcome=r['outcome'],
            bootstrap=r.get('control_tick') == 0,
            marker_ms=(b-a)/1e6, kernel_interval_union_ms=union(kernels)/1e6,
            transfer_interval_union_ms=union(copies)/1e6,
            joint_gpu_interval_union_ms=joint/1e6,
            transfer_outside_kernel_spans_ms=(joint-union(kernels))/1e6,
            non_gpu_interval_ms=(b-a-joint)/1e6,
            overlapping_gpu_interval_ms=(union(kernels)+union(copies)-joint)/1e6,
            target_kernel_records=len(kernels), target_transfer_records=len(copies),
            boundary_crossing_gpu_records=crossing,
            observed_target_context_ms=union(target_slices)/1e6 if target_slices else None,
            kernel_span_within_target_context_ms=union(intersections(kernels,target_slices))/1e6 if target_slices else None,
            kernel_span_over_other_context_ms=union(intersections(kernels,other_slices))/1e6 if slices is not None else None,
            controller_process_cpu_ms=call['controller_process_cpu_ns']/1e6,
            engine_process_cpu_ms=call['engine_process_cpu_ns']/1e6,
            engine_ready_after_gpu_ns=completion_margin,
            mailbox_wait_ms=(r['t_send']-r['t_arrival'])*1000,
            feeder_lateness_ms=(r['t_arrival']-r['t_scheduled'])*1000,
            engine_interval_ms=(r['t_engine_ready']-r['t_engine_submit'])*1000 if r.get('t_engine_ready') is not None else None,
            usable_ms=(end-r['t_scheduled'])*1000 if end is not None else None,
            deadline_slack_ms=(r['deadline']-usable)*1000 if r['deadline'] is not None and usable is not None else None,
        )
        rows.append(row)
    return dict(
        run_id=events['run_id'], engine_pid=pid, marker_ids=sorted(markers),
        overwritten_ids=sorted(overwritten), all_submissions_have_one_marker=True,
        overwritten_have_no_submission_marker=not bool(overwritten & set(markers)),
        clock_map=dict(session_start_ns=base, trace_minus_host_lower_ns=lo,
                       trace_minus_host_upper_ns=hi, width_ns=hi-lo,
                       validated_independently_by_nvtx_brackets=True),
        rows=rows, problems=issues,
        gpu_context_switches_available=slices is not None, open_context_brackets=open_contexts,
        limitation='CUPTI kernel intervals are reported spans. Context residency uses restore-start through save-end and includes switching overhead; it is not a hardware SM-active counter. Missing or open residency brackets leave scheduling attribution incomplete. CPU counters overlap GPU spans. Runnable delay versus blocking remains unknown without CPU scheduler state. An overwritten release can coincide with an older frame on the GPU; it did not submit its own work.',
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('events', type=Path)
    parser.add_argument('--sqlite', type=Path, required=True)
    parser.add_argument('--report', type=Path)
    parser.add_argument('--profiles', type=Path, required=True)
    parser.add_argument('--cell', type=Path)
    parser.add_argument('--viewer-source', type=Path, required=True)
    parser.add_argument('--viewer-python', default='/home/pulak/Desktop/latency-bound-inf-frameglass/.venv/bin/python')
    args = parser.parse_args()
    events = json.loads(args.events.read_text())
    if not events['complete']:
        raise RuntimeError('Do not publish an incomplete capture as a valid run')
    cell = args.cell or Path(events['cell_directory'])
    manifest = json.loads((cell/'manifest.json').read_text())
    records = [json.loads(line) for line in (cell/'records.jsonl').read_text().splitlines()]
    assert manifest['run_id'] == events['run_id']
    directory = args.profiles/events['run_id']; directory.mkdir(parents=True, exist_ok=False)
    original = sqlite3.connect('file:'+str(args.sqlite.resolve())+'?mode=ro', uri=True)
    verification = audit(original, events, records)
    (directory/'identity-and-time-audit.json').write_text(json.dumps(verification, indent=2)+'\n')
    if verification['problems']:
        raise RuntimeError('Trace identity or completion audit failed; retain diagnostic output')
    target = sqlite3.connect(directory/'profile.sqlite')
    original.backup(target)
    removed = {}
    for table in ('CUPTI_ACTIVITY_KIND_KERNEL', 'CUPTI_ACTIVITY_KIND_MEMCPY', 'CUPTI_ACTIVITY_KIND_MEMSET'):
        if table_exists(target, table):
            count = target.execute(f'select count(*) from {table}').fetchone()[0]
            target.execute(f'delete from {table} where ((globalPid >> 24) & 16777215) != ?', (events['engine_pid'],))
            kept = target.execute(f'select count(*) from {table}').fetchone()[0]
            removed[table] = dict(total=count, target=kept, other=count-kept)
    target.commit(); target.close(); original.close()
    shown = [r for r in sorted(records, key=lambda r: r['req_id'])
             if r['t_send'] is not None and (r['t_usable'] is not None or r['t_last_token'] is not None)]
    frames = [dict(i=r['req_id'], controller_req_id=r['req_id'], input=r['tile_id'],
                   t_send_monotonic_s=r['t_send'],
                   t_done_monotonic_s=r['t_usable'] if r['t_usable'] is not None else r['t_last_token'],
                   latency_ms=((r['t_usable'] if r['t_usable'] is not None else r['t_last_token'])-r['t_scheduled'])*1000,
                   service_latency_ms=((r['t_usable'] if r['t_usable'] is not None else r['t_last_token'])-r['t_send'])*1000,
                   prompt_ms=r['engine_prompt_ms'], n_prompt_tokens=r['n_prompt_tokens'],
                   text=r['output_text'], deadline_monotonic_s=r['deadline']) for r in shown]
    (directory/'frames.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in frames))
    for name in ('power.csv', 'gpu_util.csv', 'records.jsonl', 'manifest.json'):
        if (cell/name).exists():
            shutil.copyfile(cell/name, directory/name)
    if (cell/'power.csv').exists():
        with (directory/'gpu_clock.csv').open('w') as output:
            writer = csv.writer(output); writer.writerow(['monotonic_s', 'gpu_mhz'])
            for row in csv.DictReader((cell/'power.csv').open()):
                writer.writerow([row['t'], row.get('gpu_mhz', '')])
    meta = dict(
        name=manifest['cell_id'], run_id=events['run_id'], controller_run_id=manifest['run_id'],
        record_schema_version=manifest['record_schema_version'],
        created=manifest['wall_start'], harness_commit=manifest['harness_commit'],
        stack=manifest['stack'], serving=manifest['serving'],
        tenants=manifest['tenancy']['tenants'], load=manifest['tenancy']['load'],
        sharing=manifest['tenancy']['sharing'], tenancy=manifest['tenancy'],
        device=manifest['device'], config=manifest['config_path'], cell=manifest['cell_id'],
        frames=len(frames), period_s=manifest['cadence_s'],
        deadline_s=manifest['deadline_s'], deadline_origin='scheduled release',
        preflight=manifest.get('preflight', {}), valid_for_timing=manifest['performance_eligible'],
        device_samples=dict(run_id=manifest['run_id'], producer='harness.controller, same run', clock='CLOCK_MONOTONIC'),
        controller_schedule=manifest['schedule'], engine_pid=events['engine_pid'],
        viewer_index_to_controller_request=[r['req_id'] for r in shown],
        measurement_role='Separate profiling diagnostic, not a primary unprofiled timing run',
        trace_scope=dict(original_sqlite=str(args.sqlite), original_sha256=sha(args.sqlite),
                         displayed_gpu_records='measured engine PID only; original trace is preserved',
                         removed_from_display=removed),
        resource_co_runner=manifest.get('resource_co_runner'),
        notes='The actual controller drove this capture. Viewer indices enumerate served requests; the mapping preserves original request IDs. Displayed client latency uses scheduled release through result availability; GPU matching uses actual send windows. All outcomes, including overwrites, remain in records.jsonl. Queue-refill deadlines remain in the controller records, not a constant viewer deadline.',
    )
    (directory/'meta.json').write_text(json.dumps(meta, indent=2)+'\n')
    if args.report:
        (directory/'RAW.txt').write_text(str(args.report.resolve())+'\nSHA256 '+sha(args.report)+'\n')
    subprocess.run([args.viewer_python, '-m', 'visualizer.bundle', str(directory.resolve())],
                   cwd=args.viewer_source, env=dict(os.environ, PYTHONPATH=str(args.viewer_source.resolve())),
                   check=True)
    built = json.loads((directory/'bundle.json').read_text())
    if len(built['frames']) != len(frames):
        raise RuntimeError('Viewer and controller have different submitted-frame counts')
    telemetry = built.get('telemetry')
    (directory/'viewer-build-summary.json').write_text(json.dumps(dict(
        run_id=meta['run_id'], frames=len(frames), frame_ids=meta['viewer_index_to_controller_request'],
        frame_match=built.get('frame_match'), telemetry=telemetry, warnings=built.get('warnings'),
        measured_pid=meta['engine_pid']), indent=2)+'\n')
    print(directory)


if __name__ == '__main__':
    main()

"""Adversarial clock, identity and overlap checks; no GPU is used."""
import sqlite3

import pytest

from build_bundle import audit

M = 1_000_000
BASE = 1_000_000_000
PID = 123


def fixture():
    db = sqlite3.connect(':memory:')
    db.execute('create table TARGET_INFO_SESSION_START_TIME (systemClockNs integer)')
    db.execute('insert into TARGET_INFO_SESSION_START_TIME values (?)', (BASE,))
    db.execute('create table StringIds (id integer,value text)')
    db.execute('create table NVTX_EVENTS (start integer,end integer,text text,textId integer)')
    for ident, start, end in [(0, 10*M, 110*M), (2, 200*M, 300*M)]:
        db.execute('insert into NVTX_EVENTS values (?,?,?,NULL)', (start,end,f'frameglass frame {ident}'))
    for table in ('KERNEL','MEMCPY','MEMSET'):
        db.execute(f'create table CUPTI_ACTIVITY_KIND_{table} (start integer,end integer,correlationId integer,globalPid integer)')
    for start,end in [(20*M,60*M),(40*M,80*M),(210*M,250*M)]:
        db.execute('insert into CUPTI_ACTIVITY_KIND_KERNEL values (?,?,1,?)', (start,end,PID<<24))
    # A foreign kernel overlaps the target. It must never be counted as the target's work.
    db.execute('insert into CUPTI_ACTIVITY_KIND_KERNEL values (?,?,2,?)', (20*M,105*M,456<<24))
    db.execute('insert into CUPTI_ACTIVITY_KIND_MEMCPY values (?,?,3,?)', (15*M,30*M,PID<<24))
    db.execute('insert into CUPTI_ACTIVITY_KIND_MEMSET values (?,?,4,?)', (90*M,95*M,PID<<24))
    events = dict(run_id='fixture',engine_pid=PID,requests=[])
    records = []
    for ident,start,end,ready in [(0,10*M,110*M,100*M),(2,200*M,300*M,270*M)]:
        events['requests'].append(dict(req_id=ident,push_before_ns=BASE+start-1000,
            push_after_ns=BASE+start+1000,pop_before_ns=BASE+end-1000,pop_after_ns=BASE+end+1000,
            controller_process_cpu_ns=10*M,engine_process_cpu_ns=30*M))
        records.append(dict(req_id=ident,t_send=(BASE+start)/1e9,t_arrival=(BASE+start)/1e9,
            t_scheduled=(BASE+start)/1e9,t_usable=(BASE+end)/1e9,t_last_token=(BASE+end)/1e9,
            t_engine_submit=(BASE+start)/1e9,t_engine_ready=(BASE+ready)/1e9,
            deadline=(BASE+end+10*M)/1e9,outcome='ok',tile_id=str(ident),control_tick=None))
    records.insert(1,dict(req_id=1,t_send=None,outcome='overwritten'))
    return db,events,records


def test_gpu_overlap_counted_once_and_foreign_pid_excluded():
    db,events,records = fixture()
    result = audit(db,events,records)
    first = result['rows'][0]
    assert first['kernel_interval_union_ms'] == 60
    assert first['transfer_interval_union_ms'] == 20
    assert first['overlapping_gpu_interval_ms'] == 10
    assert first['joint_gpu_interval_union_ms'] == 70
    assert first['non_gpu_interval_ms'] == 30
    assert first['target_kernel_records'] == 2
    assert result['overwritten_ids'] == [1] and not result['problems']
    assert result['clock_map']['validated_independently_by_nvtx_brackets']


def test_overwritten_frame_does_not_mean_the_gpu_was_idle():
    db,events,records = fixture()
    # The overwritten observation can arrive at30ms, inside frame0's GPU work.
    records[1]['t_scheduled'] = (BASE+30*M)/1e9
    result = audit(db,events,records)
    assert result['overwritten_have_no_submission_marker']
    assert result['rows'][0]['joint_gpu_interval_union_ms'] == 70


def test_duplicate_frame_marker_is_ambiguous():
    db,events,records = fixture()
    db.execute("insert into NVTX_EVENTS values (1,2,'frameglass frame 0',NULL)")
    with pytest.raises(RuntimeError,match='Duplicate'):
        audit(db,events,records)


def test_overwritten_id_cannot_have_a_submission_marker():
    db,events,records = fixture()
    db.execute("insert into NVTX_EVENTS values (1,2,'frameglass frame 1',NULL)")
    with pytest.raises(RuntimeError,match='identities disagree'):
        audit(db,events,records)


def test_wrong_clock_mapping_is_rejected():
    db,events,records = fixture()
    db.execute('update TARGET_INFO_SESSION_START_TIME set systemClockNs=systemClockNs+1000000')
    with pytest.raises(RuntimeError,match='clock map'):
        audit(db,events,records)


def test_premature_completion_is_visible():
    db,events,records = fixture()
    records[0]['t_engine_ready'] = (BASE+90*M)/1e9
    result = audit(db,events,records)
    assert result['problems'][0]['problem'] == 'engine ready precedes traced target completion'


def test_context_residency_distinguishes_a_reported_kernel_span_from_its_scheduled_parts():
    db,events,records = fixture()
    db.execute('create table GPU_CONTEXT_SWITCH_EVENTS (tag integer,contextId integer,globalPid integer,timestamp integer,seqNo integer,gpuId integer)')
    for seq,(tag,owner,at) in enumerate([(8,PID,10*M),(7,PID,50*M),(8,456,50*M),
                                       (7,456,70*M),(8,PID,70*M),(7,PID,110*M)]):
        db.execute('insert into GPU_CONTEXT_SWITCH_EVENTS values (?,?,?,?,?,0)', (tag,owner,owner<<24,at,seq))
    result = audit(db,events,records)
    first = result['rows'][0]
    assert result['gpu_context_switches_available']
    assert first['kernel_interval_union_ms'] == 60
    assert first['observed_target_context_ms'] == 80
    assert first['kernel_span_within_target_context_ms'] == 40
    assert first['kernel_span_over_other_context_ms'] == 20


def test_missing_context_data_is_unknown_not_zero_execution():
    db,events,records = fixture()
    result = audit(db,events,records)
    assert not result['gpu_context_switches_available']
    assert result['rows'][0]['kernel_span_within_target_context_ms'] is None
    assert result['rows'][0]['kernel_span_over_other_context_ms'] is None

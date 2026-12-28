import asyncio
import time

from harness.feeder import run_mailbox


def test_two_clients_keep_same_release_despite_different_ready_times():
    async def scenario():
        start = time.monotonic() + 0.06
        seen = [[], []]

        async def client(index, delay):
            await asyncio.sleep(delay)

            async def send(frame):
                seen[index].append((frame.t_scheduled, frame.deadline))
                return type("Record", (), {"req_id": frame.frame_id})()

            await run_mailbox(
                send, 0.02, 3, ["tile"], {}, start_at=start, deadline_s=0.1
            )

        await asyncio.gather(client(0, 0), client(1, 0.03))
        assert seen[0] == seen[1]
        assert [x[0] for x in seen[0]] == [start + i * 0.02 for i in range(3)]
        assert all(deadline == scheduled + 0.1 for scheduled, deadline in seen[0])

    asyncio.run(scenario())

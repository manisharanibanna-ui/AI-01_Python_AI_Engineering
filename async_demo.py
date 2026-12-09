import asyncio
import random
import time


async def fake_llm_call(call_id: int) -> str:
    delay = random.uniform(1, 3)
    print(f"Call {call_id} started (delay: {delay:.2f} seconds)")
    await asyncio.sleep(delay)
    print(f"Call {call_id} finished")
    return f"Response from call {call_id}"


async def run_sequentially() -> list[str]:
    print("\nRunning sequentially...")
    results = []
    for call_id in range(1, 6):
        result = await fake_llm_call(call_id)
        results.append(result)
    return results


async def run_concurrently() -> list[str]:
    print("\nRunning concurrently...")
    tasks = [fake_llm_call(call_id) for call_id in range(1, 6)]
    return await asyncio.gather(*tasks)


async def main() -> None:
    sequential_start = time.perf_counter()
    await run_sequentially()
    sequential_time = time.perf_counter() - sequential_start

    concurrent_start = time.perf_counter()
    await run_concurrently()
    concurrent_time = time.perf_counter() - concurrent_start

    print(f"\nSequential time: {sequential_time:.2f} seconds")
    print(f"Concurrent time: {concurrent_time:.2f} seconds")
    print(
        "Concurrent execution was faster."
        if concurrent_time < sequential_time
        else "Concurrent execution was not faster."
    )


if __name__ == "__main__":
    asyncio.run(main())

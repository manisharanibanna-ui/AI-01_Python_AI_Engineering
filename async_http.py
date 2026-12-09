import asyncio

import httpx


async def fetch_url(client: httpx.AsyncClient, url: str):
    try:
        response = await client.get(url)
        response.raise_for_status()

        # Return the requested URL and its HTTP status code.
        return {"url": url, "status": response.status_code}
    except httpx.TimeoutException:
        return "Request timed out"
    except httpx.HTTPError as error:
        return str(error)


async def main() -> None:
    timeout = httpx.Timeout(5.0)

    async with httpx.AsyncClient(timeout=timeout) as client:
        urls = [
            "https://example.com",
            "https://httpbin.org/delay/1",
            "https://www.python.org",
        ]

        # Send all requests at the same time.
        results = await asyncio.gather(*(fetch_url(client, url) for url in urls))

        for result in results:
            print(result)


if __name__ == "__main__":
    asyncio.run(main())

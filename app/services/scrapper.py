from crawl4ai import WebCrawler

async def scrape_private_link(url, username, password):
    async with WebCrawler() as crawler:
        # This logs in first, then scrapes
        result = await crawler.arun(
            url=url,
            screenshot=True,
            magic=True, # Bypasses anti-bot
            authentication={"username": username, "password": password}
        )
        return result.markdown  # Returns clean text for the LLM
from crawl4ai import AsyncWebCrawler
from pypdf import PdfReader

class ToolRegistry:
    @staticmethod
    async def scrape_url(url: str, username: str = "", password: str = ""):
        async with AsyncWebCrawler() as crawler:
            # Simple auth logic
            auth = {"username": username, "password": password} if username else None
            result = await crawler.arun(url=url, authentication=auth)
            return result.asend

    @staticmethod
    def read_pdf(file_path: str):
        reader = PdfReader(file_path)
        text = ""
        for page in reader.pages:
            text += page.extract_text()
        return text
#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════════╗
║           🤖 INTELLIGENT AI SCRAPING AGENT v1.0                 ║
║   Multi-LLM Support: Claude | ChatGPT | Gemini                  ║
║   Features: Memory | Progress Tracking | Smart Extraction       ║
╚══════════════════════════════════════════════════════════════════╝
"""

import os
import re
import sys
import json
import time
import csv
import hashlib
import argparse
import textwrap
from datetime import datetime
from pathlib import Path
from urllib.parse import urljoin, urlparse
from typing import Optional

# ── Auto-install dependencies ─────────────────────────────────────────────────
def install_if_missing(packages: list[str]):
    import subprocess
    for pkg in packages:
        try:
            __import__(pkg.split("==")[0].replace("-", "_"))
        except ImportError:
            print(f"  📦 Installing {pkg}...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", pkg, "-q"])

print("🔧 Checking dependencies...")
install_if_missing([
    "requests", "beautifulsoup4", "lxml", "openai",
    "anthropic", "google-generativeai", "rich",
    "openpyxl", "fpdf2", "tqdm"
])
print("✅ All dependencies ready.\n")

import requests
from bs4 import BeautifulSoup
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn
from rich.table import Table
from rich.panel import Panel
from rich.prompt import Prompt, Confirm
from rich import print as rprint
from tqdm import tqdm
import openpyxl
from fpdf import FPDF

console = Console()

# ── Memory / Session Store ────────────────────────────────────────────────────
class AgentMemory:
    """Persistent memory across scraping sessions."""

    def __init__(self, memory_file: str = "scraper_memory.json"):
        self.memory_file = Path(memory_file)
        self.data = self._load()

    def _load(self) -> dict:
        if self.memory_file.exists():
            try:
                return json.loads(self.memory_file.read_text())
            except Exception:
                pass
        return {"sessions": [], "visited_urls": [], "extractions": []}

    def save(self):
        self.memory_file.write_text(json.dumps(self.data, indent=2))

    def add_session(self, session: dict):
        self.data["sessions"].append(session)
        self.save()

    def add_visited(self, url: str):
        if url not in self.data["visited_urls"]:
            self.data["visited_urls"].append(url)
            self.save()

    def already_visited(self, url: str) -> bool:
        return url in self.data["visited_urls"]

    def add_extraction(self, record: dict):
        self.data["extractions"].append(record)
        self.save()

    def get_summary(self) -> str:
        return (
            f"Total sessions: {len(self.data['sessions'])} | "
            f"Visited URLs: {len(self.data['visited_urls'])} | "
            f"Total extractions: {len(self.data['extractions'])}"
        )


# ── LLM Clients ───────────────────────────────────────────────────────────────
class LLMClient:
    """Unified interface for Claude, ChatGPT, and Gemini."""

    def __init__(self, provider: str, api_key: str, model: str = None):
        self.provider = provider.lower()
        self.api_key = api_key
        self.model = model
        self._setup()

    def _setup(self):
        if self.provider == "claude":
            import anthropic
            self.client = anthropic.Anthropic(api_key=self.api_key)
            self.model = self.model or "claude-opus-4-5"

        elif self.provider == "chatgpt":
            import openai
            self.client = openai.OpenAI(api_key=self.api_key)
            self.model = self.model or "gpt-4o"

        elif self.provider == "gemini":
            import google.generativeai as genai
            genai.configure(api_key=self.api_key)
            self.client = genai.GenerativeModel(self.model or "gemini-1.5-pro")

    def ask(self, system_prompt: str, user_prompt: str) -> str:
        try:
            if self.provider == "claude":
                response = self.client.messages.create(
                    model=self.model,
                    max_tokens=4096,
                    system=system_prompt,
                    messages=[{"role": "user", "content": user_prompt}]
                )
                return response.content[0].text

            elif self.provider == "chatgpt":
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt}
                    ],
                    max_tokens=4096
                )
                return response.choices[0].message.content

            elif self.provider == "gemini":
                full_prompt = f"{system_prompt}\n\n{user_prompt}"
                response = self.client.generate_content(full_prompt)
                return response.text

        except Exception as e:
            console.print(f"[red]LLM Error: {e}[/red]")
            return ""


# ── Web Scraper Core ──────────────────────────────────────────────────────────
class IntelligentScraper:
    """AI-powered scraper with memory, progress tracking, and multi-format output."""

    HEADERS = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        ),
        "Accept-Language": "en-US,en;q=0.9",
    }

    def __init__(self, llm: LLMClient, memory: AgentMemory):
        self.llm = llm
        self.memory = memory
        self.session_data = []
        self.session_id = hashlib.md5(
            str(datetime.now()).encode()
        ).hexdigest()[:8]

    # ── Fetch Page ─────────────────────────────────────────────────────────
    def fetch(self, url: str) -> Optional[BeautifulSoup]:
        try:
            resp = requests.get(url, headers=self.HEADERS, timeout=15)
            resp.raise_for_status()
            return BeautifulSoup(resp.text, "lxml")
        except Exception as e:
            console.print(f"[red]  ✗ Failed to fetch {url}: {e}[/red]")
            return None

    # ── AI Extraction ──────────────────────────────────────────────────────
    def ai_extract(self, html_text: str, user_instruction: str, url: str) -> list[dict]:
        """Use the LLM to intelligently extract data from raw HTML text."""

        # Trim to avoid token overload
        trimmed = html_text[:12000]

        system_prompt = textwrap.dedent("""
            You are an expert web data extraction agent.
            Given raw webpage text and an extraction instruction, you extract
            ONLY the requested data and return it as a valid JSON array of objects.
            Each object should have clear field names.
            Return ONLY the JSON array. No explanation, no markdown, no backticks.
            If nothing is found, return an empty array: []
        """)

        user_prompt = (
            f"URL: {url}\n\n"
            f"INSTRUCTION: {user_instruction}\n\n"
            f"PAGE TEXT:\n{trimmed}"
        )

        raw = self.llm.ask(system_prompt, user_prompt)

        # Clean and parse JSON
        raw = re.sub(r"```(?:json)?", "", raw).strip().strip("`").strip()
        try:
            result = json.loads(raw)
            if isinstance(result, list):
                return result
            elif isinstance(result, dict):
                return [result]
        except json.JSONDecodeError:
            console.print("[yellow]  ⚠ Could not parse LLM response as JSON.[/yellow]")
        return []

    # ── Discover Links ─────────────────────────────────────────────────────
    def discover_links(self, soup: BeautifulSoup, base_url: str, max_links: int = 20) -> list[str]:
        links = set()
        base_domain = urlparse(base_url).netloc
        for a in soup.find_all("a", href=True):
            href = urljoin(base_url, a["href"])
            if urlparse(href).netloc == base_domain:
                links.add(href)
        return list(links)[:max_links]

    # ── Main Scrape ────────────────────────────────────────────────────────
    def scrape(
        self,
        start_url: str,
        instruction: str,
        output_format: str = "json",
        output_file: str = None,
        max_pages: int = 1,
        crawl: bool = False,
    ):
        console.print(Panel(
            f"[bold cyan]🤖 AI Scraping Agent[/bold cyan]\n"
            f"[white]URL:[/white] {start_url}\n"
            f"[white]Task:[/white] {instruction}\n"
            f"[white]Format:[/white] {output_format.upper()} | "
            f"[white]Pages:[/white] {max_pages} | "
            f"[white]LLM:[/white] {self.llm.provider.title()} ({self.llm.model})",
            title="Session " + self.session_id,
            border_style="cyan"
        ))

        # Memory summary
        console.print(f"[dim]📚 Memory: {self.memory.get_summary()}[/dim]\n")

        urls_to_visit = [start_url]
        all_results = []

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            TimeElapsedColumn(),
            console=console,
        ) as progress:
            task = progress.add_task("[cyan]Scraping pages...", total=min(max_pages, len(urls_to_visit) + 50))

            pages_done = 0
            visited_this_session = set()

            while urls_to_visit and pages_done < max_pages:
                url = urls_to_visit.pop(0)

                if url in visited_this_session:
                    continue
                visited_this_session.add(url)

                # Memory check
                if self.memory.already_visited(url):
                    console.print(f"[dim]  ⏭ Already visited (memory): {url}[/dim]")
                    continue

                progress.update(task, description=f"[cyan]Fetching:[/cyan] {url[:60]}...")
                time.sleep(0.5)  # polite delay

                soup = self.fetch(url)
                if not soup:
                    progress.advance(task)
                    continue

                # Extract visible text
                for tag in soup(["script", "style", "nav", "footer", "header"]):
                    tag.decompose()
                text = soup.get_text(separator=" ", strip=True)

                progress.update(task, description=f"[green]🤖 AI extracting from:[/green] {url[:50]}...")

                results = self.ai_extract(text, instruction, url)

                if results:
                    for r in results:
                        r["_source_url"] = url
                        r["_scraped_at"] = datetime.now().isoformat()
                    all_results.extend(results)
                    console.print(f"  [green]✓[/green] Extracted [bold]{len(results)}[/bold] records from {url}")
                else:
                    console.print(f"  [yellow]⚠[/yellow] No data matched at {url}")

                self.memory.add_visited(url)
                pages_done += 1

                # Crawl for more links
                if crawl and pages_done < max_pages:
                    new_links = self.discover_links(soup, url)
                    urls_to_visit.extend(new_links)
                    progress.update(task, total=min(max_pages, pages_done + len(urls_to_visit)))

                progress.advance(task)

        console.print(f"\n[bold green]✅ Scraping complete![/bold green] Total records: [bold]{len(all_results)}[/bold]\n")

        if not all_results:
            console.print("[yellow]No data was extracted. Try a different instruction or URL.[/yellow]")
            return

        # Save memory
        self.memory.add_session({
            "session_id": self.session_id,
            "url": start_url,
            "instruction": instruction,
            "records": len(all_results),
            "timestamp": datetime.now().isoformat(),
        })

        # Output
        output_file = output_file or f"scraped_{self.session_id}"
        self._save(all_results, output_format, output_file)

    # ── Save Results ───────────────────────────────────────────────────────
    def _save(self, data: list[dict], fmt: str, base_name: str):
        fmt = fmt.lower()
        os.makedirs("scraper_output", exist_ok=True)

        if fmt == "json":
            path = f"scraper_output/{base_name}.json"
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)

        elif fmt == "csv":
            path = f"scraper_output/{base_name}.csv"
            keys = list({k for d in data for k in d.keys()})
            with open(path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=keys)
                writer.writeheader()
                writer.writerows(data)

        elif fmt == "excel":
            path = f"scraper_output/{base_name}.xlsx"
            wb = openpyxl.Workbook()
            ws = wb.active
            ws.title = "Scraped Data"
            keys = list({k for d in data for k in d.keys()})
            ws.append(keys)
            for row in data:
                ws.append([str(row.get(k, "")) for k in keys])
            # Style header
            from openpyxl.styles import Font, PatternFill
            for cell in ws[1]:
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill("solid", fgColor="1F4E79")
            wb.save(path)

        elif fmt == "pdf":
            path = f"scraper_output/{base_name}.pdf"
            pdf = FPDF()
            pdf.add_page()
            pdf.set_font("Helvetica", "B", 14)
            pdf.cell(0, 10, "AI Scraper Agent - Results", ln=True)
            pdf.set_font("Helvetica", "", 9)
            pdf.cell(0, 6, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  |  Records: {len(data)}", ln=True)
            pdf.ln(4)
            for i, record in enumerate(data, 1):
                pdf.set_font("Helvetica", "B", 10)
                pdf.set_fill_color(230, 240, 255)
                pdf.cell(0, 7, f"Record {i}", ln=True, fill=True)
                pdf.set_font("Helvetica", "", 9)
                for k, v in record.items():
                    val = str(v)[:120]
                    pdf.multi_cell(0, 5, f"  {k}: {val}")
                pdf.ln(2)
            pdf.output(path)

        else:
            console.print(f"[red]Unknown format '{fmt}'. Saving as JSON.[/red]")
            path = f"scraper_output/{base_name}.json"
            with open(path, "w") as f:
                json.dump(data, f, indent=2)

        console.print(f"[bold green]💾 Saved:[/bold green] [underline]{path}[/underline]")
        self._preview(data)

    def _preview(self, data: list[dict], limit: int = 5):
        if not data:
            return
        table = Table(title=f"Preview (first {min(limit, len(data))} records)", border_style="cyan")
        keys = list(data[0].keys())[:6]  # max 6 columns in preview
        for k in keys:
            table.add_column(k, max_width=30, overflow="ellipsis")
        for row in data[:limit]:
            table.add_row(*[str(row.get(k, ""))[:30] for k in keys])
        console.print(table)


# ── Interactive CLI ───────────────────────────────────────────────────────────
def interactive_mode():
    console.print(Panel(
        "[bold cyan]🤖 Intelligent AI Scraping Agent[/bold cyan]\n"
        "[dim]Multi-LLM | Memory | Progress Tracking | Multi-Format Output[/dim]",
        border_style="bright_blue"
    ))

    # LLM Setup
    console.print("\n[bold]Step 1: Choose your LLM[/bold]")
    provider = Prompt.ask(
        "Provider", choices=["claude", "chatgpt", "gemini"], default="claude"
    )
    api_key = Prompt.ask(f"Enter your {provider.title()} API key", password=True)

    model_defaults = {"claude": "claude-opus-4-5", "chatgpt": "gpt-4o", "gemini": "gemini-1.5-pro"}
    model = Prompt.ask("Model (leave blank for default)", default=model_defaults[provider])

    llm = LLMClient(provider=provider, api_key=api_key, model=model)
    memory = AgentMemory()

    # Scrape config
    console.print("\n[bold]Step 2: Configure scrape[/bold]")
    url = Prompt.ask("Enter the URL to scrape")
    instruction = Prompt.ask(
        "What should the agent extract?",
        default="Extract all product names, prices, and descriptions"
    )
    output_format = Prompt.ask(
        "Output format", choices=["json", "csv", "excel", "pdf"], default="json"
    )
    output_file = Prompt.ask("Output filename (no extension)", default=f"results_{int(time.time())}")
    max_pages = int(Prompt.ask("Max pages to scrape", default="1"))
    crawl = max_pages > 1 and Confirm.ask("Auto-crawl linked pages on same domain?", default=False)

    scraper = IntelligentScraper(llm=llm, memory=memory)
    scraper.scrape(
        start_url=url,
        instruction=instruction,
        output_format=output_format,
        output_file=output_file,
        max_pages=max_pages,
        crawl=crawl,
    )

    # Show memory summary
    console.print(f"\n[dim]📚 Memory updated: {memory.get_summary()}[/dim]")


# ── CLI Args Mode ─────────────────────────────────────────────────────────────
def cli_mode():
    parser = argparse.ArgumentParser(
        description="🤖 Intelligent AI Scraping Agent",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""
        Examples:
          python ai_scraper_agent.py --url https://quotes.toscrape.com \\
              --instruction "Extract all quotes and their authors" \\
              --format csv --llm claude --key YOUR_KEY

          python ai_scraper_agent.py --url https://books.toscrape.com \\
              --instruction "Extract book titles, prices, and ratings" \\
              --format excel --llm chatgpt --key YOUR_KEY --pages 3 --crawl
        """)
    )
    parser.add_argument("--url", required=True, help="URL to scrape")
    parser.add_argument("--instruction", required=True, help="What to extract")
    parser.add_argument("--format", default="json", choices=["json", "csv", "excel", "pdf"])
    parser.add_argument("--output", default=None, help="Output filename (no extension)")
    parser.add_argument("--llm", default="claude", choices=["claude", "chatgpt", "gemini"])
    parser.add_argument("--key", required=True, help="LLM API key")
    parser.add_argument("--model", default=None, help="Specific model name")
    parser.add_argument("--pages", type=int, default=1, help="Max pages to scrape")
    parser.add_argument("--crawl", action="store_true", help="Auto-crawl same-domain links")

    args = parser.parse_args()

    llm = LLMClient(provider=args.llm, api_key=args.key, model=args.model)
    memory = AgentMemory()
    scraper = IntelligentScraper(llm=llm, memory=memory)
    scraper.scrape(
        start_url=args.url,
        instruction=args.instruction,
        output_format=args.format,
        output_file=args.output or f"results_{int(time.time())}",
        max_pages=args.pages,
        crawl=args.crawl,
    )
    console.print(f"\n[dim]📚 Memory: {memory.get_summary()}[/dim]")


# ── Entry Point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    if len(sys.argv) > 1:
        cli_mode()
    else:
        interactive_mode()

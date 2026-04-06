"""
Data Manager — handles storage, retrieval and management of
Kerala lottery historical results using CSV (smallwins.csv) as data source.

Expected CSV columns:  Date, Series, Amount, Number
  - Date:   DD/MM/YYYY
  - Series: e.g. AK-457, KR-685
  - Amount: prize tier (100, 200, 500, 1000, 2000, 5000)
  - Number: last-4-digit winning number  (e.g. 0028)
"""

import csv
import os
from collections import defaultdict
from datetime import datetime


class DataManager:
    """Persist and query Kerala lottery draw data via CSV."""

    # Map Amount values to internal category keys
    CATEGORY_MAP = {
        '5000': '5000',
        '2000': '2000',
        '1000': '1000',
        '500':  '500',
        '200':  '200',
        '100':  '100',
    }

    def __init__(self, filepath='smallwins.csv'):
        self.filepath = filepath
        self.draws = []          # list-of-dicts grouped by (date, series)
        self._load()

    # ──────────── CSV persistence ────────────

    def _parse_date(self, date_str):
        """Convert DD/MM/YYYY → YYYY-MM-DD for sorting."""
        try:
            return datetime.strptime(date_str, '%d/%m/%Y').strftime('%Y-%m-%d')
        except ValueError:
            return date_str  # fallback: return as-is

    def _load(self):
        """Load draws from smallwins.csv.
        Each row is one winning number; rows are grouped by
        (date, series) into draw dicts."""
        if not os.path.exists(self.filepath):
            self.draws = []
            return

        # Build: { (date_iso, series): { 'prize_5000': [...], ... } }
        cat_keys = [f'prize_{c}' for c in self.CATEGORY_MAP.values()]
        groups = defaultdict(lambda: {k: [] for k in cat_keys})

        try:
            with open(self.filepath, 'r', newline='', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    date_iso = self._parse_date(row['Date'])
                    series   = row['Series']
                    amount   = row['Amount']
                    number   = row['Number'].zfill(4)

                    cat = self.CATEGORY_MAP.get(amount)
                    if cat is None:
                        continue

                    cat_key = f'prize_{cat}'
                    key = (date_iso, series)
                    groups[key][cat_key].append(number)
        except (IOError, KeyError) as e:
            print(f"  Warning: Error reading {self.filepath}: {e}")
            self.draws = []
            return

        self.draws = []
        for (date, series), cats in sorted(groups.items()):
            draw = {
                'date': date,
                'lottery_name': series,
                'prize_5000': sorted(cats.get('prize_5000', [])),
                'prize_2000': sorted(cats.get('prize_2000', [])),
                'prize_1000': sorted(cats.get('prize_1000', [])),
                'prize_500':  sorted(cats.get('prize_500', [])),
                'prize_200':  sorted(cats.get('prize_200', [])),
                'prize_100':  sorted(cats.get('prize_100', [])),
            }
            self.draws.append(draw)

    def save(self):
        """Write all draws back to CSV (one row per winning number)."""
        with open(self.filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['Date', 'Series', 'Amount', 'Number'])
            for draw in self.draws:
                # Convert YYYY-MM-DD back to DD/MM/YYYY for file consistency
                try:
                    dt = datetime.strptime(draw['date'], '%Y-%m-%d')
                    date_str = dt.strftime('%d/%m/%Y')
                except ValueError:
                    date_str = draw['date']

                for amount in ['5000', '2000', '1000', '500', '200', '100']:
                    key = f'prize_{amount}'
                    for num in draw.get(key, []):
                        writer.writerow([date_str, draw['lottery_name'], amount, num])

    # ──────────── mutations ────────────

    def add_draw(self, date, lottery_name, prize_5000, prize_1000, prize_500):
        """Add one draw result.  Numbers are lists of 4-char strings."""
        draw = {
            'date': date,
            'lottery_name': lottery_name,
            'prize_5000': [n.zfill(4) for n in prize_5000],
            'prize_2000': [],
            'prize_1000': [n.zfill(4) for n in prize_1000],
            'prize_500':  [n.zfill(4) for n in prize_500],
            'prize_200':  [],
            'prize_100':  [],
        }
        self.draws.append(draw)
        self.draws.sort(key=lambda x: x['date'])
        self.save()

    def import_bulk(self, draws_list):
        """Import a list of draw dicts (e.g. sample data)."""
        self.draws = draws_list
        self.save()

    def clear(self):
        self.draws = []
        self.save()

    # ──────────── queries ────────────

    def draw_count(self):
        return len(self.draws)

    def get_all_numbers(self, category: str):
        """Flat list of every winning number for a category across all draws."""
        key = f'prize_{category}'
        out = []
        for d in self.draws:
            out.extend(d.get(key, []))
        return out

    def get_sequences(self, category: str):
        """List-of-lists — one inner list per draw."""
        key = f'prize_{category}'
        return [d.get(key, []) for d in self.draws]

    def latest(self, n=5):
        return self.draws[-n:]
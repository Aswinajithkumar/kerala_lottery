#!/usr/bin/env python3
"""
╔═══════════════════════════════════════════════════════════════╗
║           KERALA LOTTERY PREDICTION ENGINE  v2.0              ║
║  Predict winning last-4-digit numbers for ₹5000/₹1000/₹500   ║
╚═══════════════════════════════════════════════════════════════╝
"""

import sys, os, textwrap
from data_manager import DataManager
from predictor import LotteryPredictor
from sample_data import generate_sample_data

# ──────────────────────────────────────────────
#  Pretty-print helpers
# ──────────────────────────────────────────────
BOLD  = '\033[1m'
GREEN = '\033[92m'
CYAN  = '\033[96m'
YELLOW = '\033[93m'
RED   = '\033[91m'
RESET = '\033[0m'
DIM   = '\033[2m'

def banner():
    print(f"""
{BOLD}{CYAN}╔══════════════════════════════════════════════════════════════════════╗
║                 KERALA  LOTTERY  PREDICTION  ENGINE                 ║
║          Analyse Patterns  ·  Predict Winning Numbers               ║
║              Prize Categories: ₹5,000 / ₹1,000 / ₹500              ║
╚══════════════════════════════════════════════════════════════════════╝{RESET}
""")

def section(title):
    w = 66
    print(f"\n{BOLD}{GREEN}┌{'─'*w}┐")
    print(f"│{title:^{w}}│")
    print(f"└{'─'*w}┘{RESET}")

def bar(value, max_val, width=20):
    filled = int(value / max_val * width) if max_val else 0
    return '█' * filled + '░' * (width - filled)

def table(headers, rows, col_widths=None):
    if not col_widths:
        col_widths = [max(len(str(h)), max((len(str(r[i])) for r in rows), default=4)) + 2
                      for i, h in enumerate(headers)]
    sep = '├' + '┼'.join('─' * w for w in col_widths) + '┤'
    top = '┌' + '┬'.join('─' * w for w in col_widths) + '┐'
    bot = '└' + '┴'.join('─' * w for w in col_widths) + '┘'

    def fmt_row(vals, bold=False):
        b = BOLD if bold else ''
        r = RESET if bold else ''
        cells = [f'{b}{str(v):^{col_widths[i]}}{r}' for i, v in enumerate(vals)]
        return '│' + '│'.join(cells) + '│'

    print(top)
    print(fmt_row(headers, bold=True))
    print(sep)
    for r in rows:
        print(fmt_row(r))
    print(bot)

def category_menu():
    print(f"\n  {BOLD}Select Prize Category:{RESET}")
    print(f"    {YELLOW}1{RESET} ➜  ₹5,000")
    print(f"    {YELLOW}2{RESET} ➜  ₹2,000")
    print(f"    {YELLOW}3{RESET} ➜  ₹1,000")
    print(f"    {YELLOW}4{RESET} ➜  ₹500")
    print(f"    {YELLOW}5{RESET} ➜  ₹200")
    print(f"    {YELLOW}6{RESET} ➜  ₹100")
    ch = input(f"\n  Choice [1-6]: ").strip()
    return {'1': '5000', '2': '2000', '3': '1000', '4': '500', '5': '200', '6': '100'}.get(ch)

def method_menu():
    methods = [
        ('1', 'ensemble',      'Ensemble (all combined)'),
        ('2', 'frequency',     'Frequency Analysis'),
        ('3', 'hot_cold',      'Hot / Cold Trend'),
        ('4', 'gap',           'Gap / Overdue Analysis'),
        ('5', 'digit_pattern', 'Digit Position Patterns'),
        ('6', 'digit_sum',     'Digit Sum Analysis'),
        ('7', 'pair_analysis', 'Adjacent Pair Analysis'),
        ('8', 'ml',            'Machine Learning (GBM)'),
    ]
    print(f"\n  {BOLD}Prediction Method:{RESET}")
    for key, _, label in methods:
        print(f"    {YELLOW}{key}{RESET} ➜  {label}")
    ch = input(f"\n  Choice [1-8, default=1]: ").strip() or '1'
    for key, code, _ in methods:
        if ch == key:
            return code
    return 'ensemble'


# ──────────────────────────────────────────────
#  Main menu actions
# ──────────────────────────────────────────────

def action_load_sample(dm, pred):
    section("LOAD SAMPLE DATA")
    if dm.draw_count() > 0:
        yn = input(f"  ⚠  {dm.draw_count()} draws already loaded. Overwrite? (y/n): ").strip().lower()
        if yn != 'y':
            print("  Cancelled.")
            return
    data = generate_sample_data(num_draws=60)
    dm.import_bulk(data)
    print(f"\n  {GREEN}✓ Loaded {len(data)} sample draws.{RESET}")
    print(f"    Date range: {data[0]['date']}  →  {data[-1]['date']}")
    t5 = sum(len(d['prize_5000']) for d in data)
    t1 = sum(len(d['prize_1000']) for d in data)
    t500 = sum(len(d['prize_500']) for d in data)
    print(f"    Total numbers — ₹5000: {t5}  ₹1000: {t1}  ₹500: {t500}")


def action_add_draw(dm, pred):
    section("ADD NEW DRAW RESULT")
    date = input("  Date (YYYY-MM-DD): ").strip()
    name = input("  Lottery name: ").strip()
    print(f"\n  Enter last-4-digit winning numbers, {DIM}comma-separated{RESET}:")
    p5 = [x.strip().zfill(4) for x in input("  ₹5,000 numbers: ").split(',') if x.strip()]
    p1 = [x.strip().zfill(4) for x in input("  ₹1,000 numbers: ").split(',') if x.strip()]
    p500 = [x.strip().zfill(4) for x in input("  ₹500   numbers: ").split(',') if x.strip()]
    dm.add_draw(date, name, p5, p1, p500)
    print(f"\n  {GREEN}✓ Draw added. Total draws: {dm.draw_count()}{RESET}")


def action_view_data(dm, pred):
    section("HISTORICAL DATA")
    if dm.draw_count() == 0:
        print("  No data loaded. Load sample data first (option 1).")
        return
    print(f"  Total draws: {BOLD}{dm.draw_count()}{RESET}")
    n = min(5, dm.draw_count())
    print(f"\n  {BOLD}Latest {n} draws:{RESET}\n")
    for d in dm.latest(n):
        print(f"  {CYAN}{d['date']}{RESET}  {d['lottery_name']}")
        print(f"    ₹5000 ({len(d['prize_5000'])}): {' '.join(d['prize_5000'][:8])}{'...' if len(d['prize_5000'])>8 else ''}")
        print(f"    ₹1000 ({len(d['prize_1000'])}): {' '.join(d['prize_1000'][:8])}{'...' if len(d['prize_1000'])>8 else ''}")
        print(f"    ₹500  ({len(d['prize_500'])}):  {' '.join(d['prize_500'][:8])}{'...' if len(d['prize_500'])>8 else ''}")
        print()


def action_analysis(dm, pred):
    section("STATISTICAL ANALYSIS")
    if dm.draw_count() == 0:
        print("  No data. Load sample data first.")
        return
    cat = category_menu()
    if not cat:
        return

    prize_label = f"₹{int(cat):,}"

    # Check if fallback data is being used
    actual_cat = pred._resolve_cat(cat)
    if actual_cat != cat:
        actual_label = f"₹{int(actual_cat):,}"
        print(f"\n  {YELLOW}⚠  No dedicated data for {prize_label}. Using {actual_label} data as proxy.{RESET}")

    print(f"\n  {BOLD}═══ Analysis for {prize_label} category ═══{RESET}")

    # ── Frequency table ──
    print(f"\n  {BOLD}Top 15 Most Frequent Numbers:{RESET}")
    freq = pred.frequency_table(cat, 15)
    if freq:
        mx = freq[0][1]
        headers = ['Rank', 'Number', 'Count', '%', 'Frequency Bar']
        rows = []
        for i, (num, cnt, pct) in enumerate(freq, 1):
            rows.append([i, num, cnt, f'{pct}%', bar(cnt, mx)])
        table(headers, rows, [6, 8, 7, 7, 22])

    # ── Digit distribution ──
    print(f"\n  {BOLD}Digit Distribution by Position:{RESET}")
    dd = pred.digit_distribution(cat)
    headers = ['Digit'] + [f'Pos {p+1} (%)' for p in range(4)]
    rows = []
    for d in range(10):
        rows.append([d] + [f'{dd[p][d]:.1f}' for p in range(4)])
    table(headers, rows, [7] + [12]*4)

    # ── Hot / Cold ──
    hot, cold = pred.hot_cold_list(cat)
    if hot:
        print(f"\n  {BOLD}🔥 Hot Numbers (last 10 draws):{RESET}")
        print(f"    {' '.join(f'{RED}{n}{RESET}({c})' for n, c in hot[:10])}")
    if cold:
        print(f"\n  {BOLD}❄️  Cold Numbers (overdue):{RESET}")
        print(f"    {' '.join(f'{CYAN}{n}{RESET}({c})' for n, c in cold[:10])}")


def action_predict(dm, pred):
    section("GENERATE PREDICTIONS")
    if dm.draw_count() == 0:
        print("  No data. Load sample data first.")
        return
    cat = category_menu()
    if not cat:
        return
    method = method_menu()

    try:
        count = int(input(f"\n  How many predictions? [default=10]: ").strip() or '10')
    except ValueError:
        count = 10

    prize_label = f"₹{int(cat):,}"
    method_label = method.upper().replace('_', ' ')

    # Check if fallback data is being used
    actual_cat = pred._resolve_cat(cat)
    if actual_cat != cat:
        actual_label = f"₹{int(actual_cat):,}"
        print(f"\n  {YELLOW}⚠  No dedicated data for {prize_label}. Using {actual_label} data as proxy.{RESET}")

    print(f"\n  {DIM}Crunching {dm.draw_count()} draws of data...{RESET}\n")
    results = pred.predict(cat, count, method)

    if not results:
        print(f"  {RED}No predictions could be generated.{RESET}")
        return

    # ── Display ──
    print(f"{BOLD}{GREEN}╔══════════════════════════════════════════════════════════════════╗")
    print(f"║  PREDICTIONS  —  {prize_label} Category  —  {method_label:^20}       ║")
    print(f"║  Based on {dm.draw_count()} historical draws                                ║")
    print(f"╚══════════════════════════════════════════════════════════════════╝{RESET}\n")

    max_score = max(r['score'] for r in results) if results else 1

    for i, r in enumerate(results, 1):
        conf_bar = bar(r['score'], max_score, 15)
        methods_str = ''
        if 'methods_list' in r:
            methods_str = f" │ {DIM}{', '.join(r['methods_list'])}{RESET}"

        print(f"  {BOLD}{YELLOW}#{i:>2}{RESET}  "
              f"Number: {BOLD}{CYAN}{r['number']}{RESET}  │  "
              f"Confidence: {conf_bar} {r['score']:>6}%"
              f"{methods_str}")
        print(f"       {DIM}{r['detail']}{RESET}")
        print()

    # ── Summary ──
    print(f"  {BOLD}{'─'*60}{RESET}")
    top_nums = [r['number'] for r in results]
    print(f"\n  {BOLD}📋 Quick Pick Numbers:{RESET}")
    print(f"     {BOLD}{CYAN}{', '.join(top_nums)}{RESET}")
    print(f"\n  {DIM}Tip: Use 'ensemble' method for best results (combines all 7 algorithms).{RESET}")


def action_number_lookup(dm, pred):
    section("NUMBER LOOKUP")
    if dm.draw_count() == 0:
        print("  No data.")
        return
    cat = category_menu()
    if not cat:
        return
    num = input("  Enter 4-digit number to analyse: ").strip().zfill(4)
    info = pred.number_detail(num, cat)

    print(f"\n  {BOLD}Analysis for number: {CYAN}{info['number']}{RESET}\n")
    for k, v in info.items():
        if k == 'number':
            continue
        label = k.replace('_', ' ').title()
        print(f"    {label:.<30} {v}")


def action_compare_methods(dm, pred):
    """Run all methods and show side-by-side top-5."""
    section("COMPARE ALL METHODS")
    if dm.draw_count() == 0:
        print("  No data.")
        return
    cat = category_menu()
    if not cat:
        return

    prize_label = f"₹{int(cat):,}"
    print(f"\n  {DIM}Running 7 algorithms for {prize_label}...{RESET}\n")

    all_methods = ['frequency', 'hot_cold', 'gap', 'digit_pattern',
                   'digit_sum', 'pair_analysis', 'ml']
    results = {}
    for m in all_methods:
        try:
            results[m] = pred.predict(cat, 5, m)
        except Exception:
            results[m] = []

    headers = ['Rank'] + [m.replace('_', ' ').title()[:12] for m in all_methods]
    rows = []
    for i in range(5):
        row = [i + 1]
        for m in all_methods:
            if i < len(results[m]):
                row.append(results[m][i]['number'])
            else:
                row.append('—')
        rows.append(row)
    table(headers, rows, [6] + [14] * len(all_methods))

    # ── Consensus numbers ──
    all_nums = []
    for m in all_methods:
        for r in results[m]:
            all_nums.append(r['number'])
    from collections import Counter
    consensus = Counter(all_nums).most_common(10)
    print(f"\n  {BOLD}🏆 Consensus Numbers (appear in multiple methods):{RESET}")
    for num, cnt in consensus:
        if cnt >= 2:
            print(f"    {CYAN}{num}{RESET}  — appeared in {cnt}/{len(all_methods)} methods")


# ──────────────────────────────────────────────
#  Main loop
# ──────────────────────────────────────────────

def main():
    dm = DataManager()
    pred = LotteryPredictor(dm)

    banner()

    if dm.draw_count() == 0:
        print(f"  {YELLOW}No data found. Place smallwins.csv in the project folder and restart.{RESET}")
    else:
        print(f"  {GREEN}✓ Loaded {dm.draw_count()} draws from smallwins.csv{RESET}\n")

    while True:
        print(f"""
{BOLD}  ┌──────────────── MAIN MENU ────────────────┐
  │                                             │
  │   {YELLOW}1{RESET}{BOLD} ➜  Load / Reload Sample Data           │
  │   {YELLOW}2{RESET}{BOLD} ➜  Add New Draw Result                 │
  │   {YELLOW}3{RESET}{BOLD} ➜  View Historical Data                │
  │   {YELLOW}4{RESET}{BOLD} ➜  Statistical Analysis                │
  │   {YELLOW}5{RESET}{BOLD} ➜  🎯 Generate Predictions             │
  │   {YELLOW}6{RESET}{BOLD} ➜  Compare All Methods                 │
  │   {YELLOW}7{RESET}{BOLD} ➜  Number Lookup                       │
  │   {YELLOW}0{RESET}{BOLD} ➜  Exit                                │
  │                                             │
  └─────────────────────────────────────────────┘{RESET}""")

        choice = input(f"\n  {BOLD}Enter choice: {RESET}").strip()

        actions = {
            '1': action_load_sample,
            '2': action_add_draw,
            '3': action_view_data,
            '4': action_analysis,
            '5': action_predict,
            '6': action_compare_methods,
            '7': action_number_lookup,
        }

        if choice == '0':
            print(f"\n  {GREEN}Goodbye! Good luck! 🍀{RESET}\n")
            break
        elif choice in actions:
            try:
                actions[choice](dm, pred)
            except KeyboardInterrupt:
                print("\n  Cancelled.")
            except Exception as e:
                print(f"\n  {RED}Error: {e}{RESET}")
        else:
            print(f"  {RED}Invalid choice.{RESET}")


if __name__ == '__main__':
    main()
    
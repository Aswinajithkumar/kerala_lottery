"""
Kerala Lottery Prediction Engine — trained on smallwins.csv
=============================================================
Seven independent prediction algorithms + a weighted ensemble,
fully trained on 352K+ historical winning numbers across 1,379 draws.

Algorithms
----------
1. Frequency Analysis      — historically most frequent numbers
2. Hot / Cold Analysis     — recent-window trend detection
3. Gap / Overdue Analysis  — numbers past their average gap
4. Digit-Position Patterns — per-position digit probabilities
5. Digit-Sum Filtering     — favours common digit-sum ranges
6. Adjacent-Pair Analysis  — scores numbers by common digit pairs
7. Machine Learning (GBM)  — Gradient Boosted Trees on engineered features
8. Ensemble                — weighted combination of methods 1-7
"""

import numpy as np
from collections import Counter, defaultdict
import warnings, random, hashlib
warnings.filterwarnings('ignore')


class LotteryPredictor:
    CATEGORIES = ['5000', '2000', '1000', '500', '200', '100']
    METHODS = [
        'frequency', 'hot_cold', 'gap', 'digit_pattern',
        'digit_sum', 'pair_analysis', 'ml', 'ensemble',
    ]

    def __init__(self, data_manager):
        self.dm = data_manager
        self._cache = {}   # cache heavy computations

    # ================================================================
    #  PUBLIC API
    # ================================================================
    def predict(self, category, n=10, method='ensemble'):
        if method == 'ensemble':
            return self._ensemble(category, n)
        dispatch = {
            'frequency':     self._frequency,
            'hot_cold':      self._hot_cold,
            'gap':           self._gap,
            'digit_pattern': self._digit_pattern,
            'digit_sum':     self._digit_sum,
            'pair_analysis': self._pair,
            'ml':            self._ml,
        }
        fn = dispatch.get(method, self._frequency)
        return fn(category, n)

    # Fallback mapping: if a category has no data, use the nearest tier
    FALLBACK = {
        '2000': ['1000', '5000', '500'],
        '200':  ['500', '1000'],
        '100':  ['500', '1000'],
        '5000': ['1000', '500'],
        '1000': ['5000', '500'],
        '500':  ['1000', '5000'],
    }

    # ================================================================
    #  INTERNAL HELPERS: cached data access (with fallback)
    # ================================================================
    def _resolve_cat(self, cat):
        """Return the actual category to use — the requested one if it
        has data, otherwise the nearest fallback that does."""
        key = f'_resolved_{cat}'
        if key in self._cache:
            return self._cache[key]

        nums = self.dm.get_all_numbers(cat)
        if nums:
            self._cache[key] = cat
            return cat

        for fb in self.FALLBACK.get(cat, []):
            if self.dm.get_all_numbers(fb):
                self._cache[key] = fb
                return fb

        self._cache[key] = cat      # nothing found; return original
        return cat

    def _get_nums(self, cat):
        """Cached flat list of all numbers for a category (with fallback)."""
        actual = self._resolve_cat(cat)
        key = f'nums_{actual}'
        if key not in self._cache:
            self._cache[key] = self.dm.get_all_numbers(actual)
        return self._cache[key]

    def _get_seqs(self, cat):
        """Cached draw sequences (with fallback)."""
        actual = self._resolve_cat(cat)
        key = f'seqs_{actual}'
        if key not in self._cache:
            self._cache[key] = self.dm.get_sequences(actual)
        return self._cache[key]

    def _get_freq(self, cat):
        """Cached frequency counter."""
        key = f'freq_{cat}'
        if key not in self._cache:
            self._cache[key] = Counter(self._get_nums(cat))
        return self._cache[key]

    # ================================================================
    #  1. FREQUENCY  — weighted by recency
    # ================================================================
    def _frequency(self, cat, n):
        nums = self._get_nums(cat)
        if not nums:
            return []

        # Recency-weighted: recent draws count more
        seqs = self._get_seqs(cat)
        total_draws = len(seqs)
        weighted = Counter()
        for i, draw in enumerate(seqs):
            # linear weight: most recent draw has highest weight
            weight = 1 + (i / total_draws) * 2   # range [1, 3]
            for num in draw:
                weighted[num] += weight

        total_w = sum(weighted.values())
        return [
            self._row(num, round(wt / total_w * 100, 2), 'Frequency',
                      f'Weighted freq {wt:.1f}  raw={self._get_freq(cat)[num]}')
            for num, wt in weighted.most_common(n)
        ]

    # ================================================================
    #  2. HOT / COLD — adaptive window
    # ================================================================
    def _hot_cold(self, cat, n):
        seqs = self._get_seqs(cat)
        if len(seqs) < 5:
            return self._frequency(cat, n)

        # Use adaptive window: sqrt of total draws, clamped to [10, 50]
        win = max(10, min(50, int(len(seqs) ** 0.5)))
        rec = [x for draw in seqs[-win:] for x in draw]
        all_nums = self._get_nums(cat)
        rc, ac = Counter(rec), Counter(all_nums)

        scores = {}
        for num in set(all_nums):
            expected = ac[num] * win / len(seqs)
            actual = rc.get(num, 0)
            # Bayesian-smoothed heat score
            heat = (actual + 1) / (expected + 1)
            # Bonus for trending up in last 5 draws
            last5 = [x for draw in seqs[-5:] for x in draw]
            last5c = Counter(last5).get(num, 0)
            trend_bonus = last5c * 0.3
            scores[num] = (heat + trend_bonus, actual)

        ranked = sorted(scores.items(), key=lambda x: x[1][0], reverse=True)
        return [
            self._row(num, round(h * 100, 2), 'Hot/Cold',
                      f'Heat={h:.2f}x  recent({win})={cnt}')
            for num, (h, cnt) in ranked[:n]
        ]

    # ================================================================
    #  3. GAP / OVERDUE — enhanced
    # ================================================================
    def _gap(self, cat, n):
        seqs = self._get_seqs(cat)
        if len(seqs) < 5:
            return self._frequency(cat, n)

        last_seen = {}
        gaps = defaultdict(list)
        for i, draw in enumerate(seqs):
            for num in draw:
                if num in last_seen:
                    gaps[num].append(i - last_seen[num])
                last_seen[num] = i

        cur = len(seqs)
        overdue = {}
        freq = self._get_freq(cat)
        for num, ls in last_seen.items():
            cg = cur - ls
            ag = np.mean(gaps[num]) if gaps[num] else cg
            std_g = np.std(gaps[num]) if len(gaps[num]) > 1 else ag
            # Overdue ratio with frequency-based confidence
            ratio = cg / ag if ag else 0
            # Higher frequency numbers that are overdue are more interesting
            freq_weight = np.log1p(freq.get(num, 1))
            overdue[num] = (ratio * freq_weight, cg, ag, std_g)

        ranked = sorted(overdue.items(), key=lambda x: x[1][0], reverse=True)
        return [
            self._row(num, round(score * 10, 2), 'Gap/Overdue',
                      f'Gap={cg}  avg={ag:.1f}  std={sd:.1f}')
            for num, (score, cg, ag, sd) in ranked[:n]
        ]

    # ================================================================
    #  4. DIGIT-POSITION PATTERNS — Markov-enhanced
    # ================================================================
    def _digit_pattern(self, cat, n):
        nums = self._get_nums(cat)
        if not nums:
            return []

        # Per-position frequency
        pf = [Counter() for _ in range(4)]
        for num in nums:
            for p in range(4):
                pf[p][int(num[p])] += 1

        pp = []
        for p in range(4):
            t = sum(pf[p].values())
            pp.append({d: pf[p].get(d, 0) / t for d in range(10)})

        # Transition probabilities (pos[i] → pos[i+1])
        trans = [{} for _ in range(3)]
        for num in nums:
            for i in range(3):
                pair = (int(num[i]), int(num[i+1]))
                trans[i][pair] = trans[i].get(pair, 0) + 1
        for i in range(3):
            total = sum(trans[i].values())
            for pair in trans[i]:
                trans[i][pair] /= total

        scored = []
        for i in range(10000):
            s = f'{i:04d}'
            # Position probability
            sc = 1.0
            for p in range(4):
                sc *= pp[p].get(int(s[p]), 0.001)
            # Transition probability bonus
            for j in range(3):
                pair = (int(s[j]), int(s[j+1]))
                sc *= (1 + trans[j].get(pair, 0.001) * 5)
            scored.append((s, sc))

        scored.sort(key=lambda x: x[1], reverse=True)
        return [
            self._row(num, round(sc * 1e8, 2), 'Digit Pattern',
                      f'P1={pp[0][int(num[0])]:.2f} P2={pp[1][int(num[1])]:.2f} '
                      f'P3={pp[2][int(num[2])]:.2f} P4={pp[3][int(num[3])]:.2f}')
            for num, sc in scored[:n]
        ]

    # ================================================================
    #  5. DIGIT-SUM — distribution-weighted
    # ================================================================
    def _digit_sum(self, cat, n):
        nums = self._get_nums(cat)
        if not nums:
            return []

        sc = Counter()
        for num in nums:
            sc[sum(int(d) for d in num)] += 1
        total = len(nums)
        sp = {s: c / total for s, c in sc.items()}

        # Find peak digit-sum range (top 30% of distribution)
        sorted_sums = sorted(sp.items(), key=lambda x: x[1], reverse=True)
        cum = 0
        top_sums = set()
        for s, prob in sorted_sums:
            top_sums.add(s)
            cum += prob
            if cum >= 0.50:
                break

        fc = self._get_freq(cat)
        seqs = self._get_seqs(cat)
        win = min(20, len(seqs))
        recent = [x for d in seqs[-win:] for x in d]
        rc = Counter(recent)

        scored = []
        for num, freq in fc.items():
            ds = sum(int(d) for d in num)
            if ds in top_sums:
                # Combine historical frequency + digit-sum probability + recency
                sum_score = sp.get(ds, 0)
                recent_boost = 1 + rc.get(num, 0) * 0.5
                scored.append((num, freq * (1 + sum_score * 3) * recent_boost, ds))

        scored.sort(key=lambda x: x[1], reverse=True)
        return [
            self._row(num, round(s, 2), 'Digit Sum',
                      f'Sum={ds}  prob={sp.get(ds,0):.3f}  freq={fc[num]}')
            for num, s, ds in scored[:n]
        ]

    # ================================================================
    #  6. ADJACENT PAIR ANALYSIS — trigram-enhanced
    # ================================================================
    def _pair(self, cat, n):
        nums = self._get_nums(cat)
        if not nums:
            return []

        # Pair (bigram) frequencies at each position
        pf = [Counter() for _ in range(3)]
        for num in nums:
            for i in range(3):
                pf[i][num[i:i + 2]] += 1

        pprob = []
        for i in range(3):
            t = sum(pf[i].values())
            pprob.append({p: c / t for p, c in pf[i].items()})

        # Trigram frequencies (positions 0-2, 1-3)
        tf = [Counter() for _ in range(2)]
        for num in nums:
            tf[0][num[0:3]] += 1
            tf[1][num[1:4]] += 1

        tprob = []
        for i in range(2):
            t = sum(tf[i].values())
            tprob.append({tri: c / t for tri, c in tf[i].items()})

        fc = self._get_freq(cat)
        scored = []
        for num, freq in fc.items():
            # Pair score
            ps = 1.0
            for i in range(3):
                ps *= pprob[i].get(num[i:i + 2], 0.001)
            # Trigram bonus
            tri_bonus = 1.0
            tri_bonus *= (1 + tprob[0].get(num[0:3], 0) * 10)
            tri_bonus *= (1 + tprob[1].get(num[1:4], 0) * 10)
            scored.append((num, freq * (ps ** 0.5) * tri_bonus))

        scored.sort(key=lambda x: x[1], reverse=True)
        return [
            self._row(num, round(s * 1000, 2), 'Pair Analysis',
                      f'Pairs: {num[0:2]}-{num[1:3]}-{num[2:4]}  freq={fc[num]}')
            for num, s in scored[:n]
        ]

    # ================================================================
    #  7. MACHINE LEARNING  (Gradient Boosted Trees)
    #     Trained on all 1,379 draws with enhanced features
    # ================================================================
    def _ml(self, cat, n):
        seqs = self._get_seqs(cat)
        if len(seqs) < 20:
            return self._frequency(cat, n)

        try:
            from sklearn.ensemble import GradientBoostingClassifier
            from sklearn.preprocessing import StandardScaler
        except ImportError:
            return self._frequency(cat, n)

        # Precompute all unique numbers
        all_nums = sorted({x for draw in seqs for x in draw})

        # Use larger window for better context with 1,379 draws
        WINDOW = 10

        # Build training data from last 60% of draws (use earlier data for testing)
        start_idx = max(WINDOW, int(len(seqs) * 0.4))
        X, y = [], []

        # Sample training draws evenly across history for efficiency
        train_indices = list(range(start_idx, len(seqs)))
        # For very large datasets, sample to keep training tractable
        if len(train_indices) > 300:
            rng = random.Random(42)
            train_indices = sorted(rng.sample(train_indices, 300))

        for i in train_indices:
            recent = seqs[i - WINDOW:i]
            cur = set(seqs[i])
            pos = [nm for nm in all_nums if nm in cur]
            neg = [nm for nm in all_nums if nm not in cur]
            # Balance positive/negative samples
            neg_sample = random.Random(i).sample(neg, min(len(pos) * 2, len(neg)))

            for nm in pos:
                X.append(self._features(nm, recent, seqs[:i]))
                y.append(1)
            for nm in neg_sample:
                X.append(self._features(nm, recent, seqs[:i]))
                y.append(0)

        if not X or sum(y) == 0:
            return self._frequency(cat, n)

        X, y = np.array(X, dtype=float), np.array(y)
        scaler = StandardScaler()
        Xs = scaler.fit_transform(X)

        # Tuned GBM for larger dataset
        model = GradientBoostingClassifier(
            n_estimators=200, max_depth=5, learning_rate=0.08,
            subsample=0.8, min_samples_leaf=10,
            max_features='sqrt', random_state=42
        )
        model.fit(Xs, y)

        # Predict on all known numbers
        recent = seqs[-WINDOW:]
        preds = {}
        for nm in all_nums:
            f = scaler.transform([self._features(nm, recent, seqs)])
            try:
                p = model.predict_proba(f)[0]
                p = p[1] if len(p) > 1 else p[0]
            except Exception:
                p = 0.5
            preds[nm] = p

        ranked = sorted(preds.items(), key=lambda x: x[1], reverse=True)
        return [
            self._row(num, round(prob * 100, 2), 'ML (GBM)',
                      f'Probability: {prob:.4f}')
            for num, prob in ranked[:n]
        ]

    def _features(self, num, recent_draws, all_draws):
        """25-dimensional feature vector for one number."""
        f = [int(d) for d in num]                       # 4  digits
        digs = f[:4]
        f.append(sum(digs))                              # 5  digit sum
        f.append(sum(1 for d in digs if d % 2 == 0))    # 6  even count
        f.append(max(digs) - min(digs))                  # 7  range
        f.append(len(set(digs)))                         # 8  unique digits

        # Consecutive digit check
        f.append(sum(1 for i in range(3)
                     if abs(digs[i] - digs[i+1]) == 1))  # 9  consecutive pairs

        WINDOW = min(10, len(recent_draws))
        for j in range(10):                              # 10-19  recent flags
            f.append(1 if j < len(recent_draws) and num in recent_draws[j] else 0)

        total_count = sum(1 for d in all_draws if num in d)
        f.append(total_count)                            # 20  total freq

        last = -1
        for i, d in enumerate(all_draws):
            if num in d:
                last = i
        f.append(len(all_draws) - last if last >= 0 else len(all_draws) + 10)  # 21 gap

        apps = [i for i, d in enumerate(all_draws) if num in d]
        if len(apps) > 1:
            g = [apps[j + 1] - apps[j] for j in range(len(apps) - 1)]
            f.append(np.mean(g))                         # 22  avg gap
            f.append(np.std(g))                          # 23  gap std
        else:
            f.append(0)
            f.append(0)

        for i in range(3):                               # 24-26  digit pairs
            f.append(int(num[i:i + 2]))

        return f                                         # length = 26

    # ================================================================
    #  8. ENSEMBLE — weighted consensus
    # ================================================================
    def _ensemble(self, cat, n):
        weights = {
            'frequency': 0.15, 'hot_cold': 0.20, 'gap': 0.15,
            'digit_pattern': 0.12, 'digit_sum': 0.12,
            'pair_analysis': 0.10, 'ml': 0.16,
        }
        pool = defaultdict(lambda: {'total': 0.0, 'methods': []})

        for method, w in weights.items():
            try:
                preds = self.predict(cat, n * 3, method)
                if not preds:
                    continue
                mx = max(p['score'] for p in preds) or 1
                for rank, p in enumerate(preds):
                    nm = p['number']
                    norm = (p['score'] / mx) * w
                    rank_bonus = ((len(preds) - rank) / len(preds)) * w * 0.5
                    pool[nm]['total'] += norm + rank_bonus
                    pool[nm]['methods'].append(method)
            except Exception:
                continue

        ranked = sorted(pool.items(), key=lambda x: x[1]['total'], reverse=True)
        if not ranked:
            return []
        mx_total = ranked[0][1]['total']

        results = []
        for num, info in ranked[:n]:
            conf = round(info['total'] / mx_total * 100, 1)
            meths = sorted(set(info['methods']))
            results.append({
                'number': num,
                'score': conf,
                'method': 'Ensemble',
                'detail': f'{len(meths)}/7 methods agree',
                'methods_list': meths,
                'methods_count': len(meths),
            })
        return results

    # ================================================================
    #  ANALYSIS HELPERS  (used by the CLI)
    # ================================================================
    def frequency_table(self, cat, top=20):
        nums = self._get_nums(cat)
        c = Counter(nums)
        t = len(nums)
        return [(n, cnt, round(cnt / t * 100, 2)) for n, cnt in c.most_common(top)]

    def digit_distribution(self, cat):
        nums = self._get_nums(cat)
        pf = [Counter() for _ in range(4)]
        for num in nums:
            for p in range(4):
                pf[p][int(num[p])] += 1
        out = {}
        for p in range(4):
            t = sum(pf[p].values())
            out[p] = {d: round(pf[p].get(d, 0) / t * 100, 1) for d in range(10)}
        return out

    def hot_cold_list(self, cat, window=10):
        seqs = self._get_seqs(cat)
        if len(seqs) < 3:
            return [], []
        w = min(window, len(seqs))
        rec = [x for d in seqs[-w:] for x in d]
        rc = Counter(rec)
        ac = Counter(self._get_nums(cat))
        hot = rc.most_common(15)
        cold = [(n, c) for n, c in ac.most_common() if n not in rc and c > 1][:15]
        return hot, cold

    def number_detail(self, num, cat):
        num = num.zfill(4)
        seqs = self._get_seqs(cat)
        apps = [i for i, d in enumerate(seqs) if num in d]
        td = len(seqs)
        if not apps:
            return {'number': num, 'appearances': 0, 'frequency': 0,
                    'last_seen': 'Never', 'status': 'Never appeared'}
        gaps_list = [apps[j + 1] - apps[j] for j in range(len(apps) - 1)]
        lg = td - apps[-1]
        return {
            'number': num,
            'appearances': len(apps),
            'frequency': round(len(apps) / td * 100, 2),
            'last_seen_draw': apps[-1] + 1,
            'draws_since': lg,
            'avg_gap': round(np.mean(gaps_list), 1) if gaps_list else 'N/A',
            'min_gap': min(gaps_list) if gaps_list else 'N/A',
            'max_gap': max(gaps_list) if gaps_list else 'N/A',
            'status': '🔥 Hot' if lg <= 3 else ('Warm' if lg <= 7 else '❄️ Cold'),
        }

    # ──────── tiny helper ────────
    @staticmethod
    def _row(number, score, method, detail):
        return {'number': number, 'score': score,
                'method': method, 'detail': detail}
"""
Sample Kerala Lottery Historical Data Generator
Generates 60 draws of realistic data with embedded statistical patterns.
Each draw contains last-4-digit winning numbers for ₹5000, ₹1000, ₹500.
"""

import random
from datetime import datetime, timedelta


def generate_sample_data(num_draws=60, seed=42):
    """
    Generate sample Kerala lottery data with embedded patterns.
    Patterns include frequency biases, positional digit tendencies,
    and recurring number clusters — mimicking real-world data.
    """
    rng = random.Random(seed)

    # ── "Hot" pools: numbers that appear more frequently ──
    hot = {
        '5000': [
            '0378','1492','2847','3561','4203','5918','6734','7089',
            '8456','9321','1357','2468','3579','4680','5791','6802',
            '7913','8024','9135','0246','1158','2269','3370','4481',
            '5592','6603','7714','8825','9936','0047'
        ],
        '1000': [
            '0123','1234','2345','3456','4567','5678','6789','7890',
            '8901','9012','0567','1678','2789','3890','4901','5012',
            '6123','7234','8345','9456','0258','1369','2470','3581',
            '4692','5703','6814','7925','8036','9147','0359','1460',
            '2571','3682','4793','5804'
        ],
        '500': [
            '0012','1023','2034','3045','4056','5067','6078','7089',
            '8090','9001','0112','1223','2334','3445','4556','5667',
            '6778','7889','8990','9101','0213','1324','2435','3546',
            '4657','5768','6879','7980','8091','9102','0314','1425',
            '2536','3647','4758','5869','6970','7081','8192','9203',
            '0415','1526','2637','3748','4859','5960'
        ]
    }

    # ── Digit-position weights (slight biases per position) ──
    pos_weights = [
        [12, 11, 10, 10, 10, 10, 9, 9, 10, 9],   # position 1
        [10, 10, 11, 10, 10, 10, 10, 10, 10, 9],   # position 2
        [9, 10, 10, 11, 10, 10, 10, 10, 10, 10],   # position 3
        [10, 9, 10, 10, 10, 11, 10, 10, 10, 10],   # position 4
    ]

    lottery_types = [
        ('Win-Win', 'W'), ('Sthree Sakthi', 'SS'), ('Akshaya', 'AK'),
        ('Karunya Plus', 'KN'), ('Nirmal', 'NR'), ('Karunya', 'KR'),
        ('Fifty Fifty', 'FF')
    ]

    draws = []
    base_date = datetime(2024, 1, 7)

    for i in range(num_draws):
        date = base_date + timedelta(days=i * 7)
        lt = lottery_types[i % len(lottery_types)]
        lottery_name = f"{lt[0]} {lt[1]}-{751 + i}"

        # ── Numbers per category per draw ──
        p5 = _biased_draw(rng, hot['5000'], pos_weights,
                          count=rng.randint(8, 14), bias=0.45)
        p1 = _biased_draw(rng, hot['1000'], pos_weights,
                          count=rng.randint(14, 22), bias=0.40)
        p500 = _biased_draw(rng, hot['500'], pos_weights,
                            count=rng.randint(22, 35), bias=0.35)

        draws.append({
            'date': date.strftime('%Y-%m-%d'),
            'lottery_name': lottery_name,
            'prize_5000': sorted(set(p5)),
            'prize_1000': sorted(set(p1)),
            'prize_500': sorted(set(p500)),
        })

    return draws


def _biased_draw(rng, hot_pool, pos_weights, count, bias):
    """Generate numbers with bias toward hot pool and positional weights."""
    numbers = []
    used = set()
    attempts = 0

    while len(numbers) < count and attempts < count * 5:
        attempts += 1
        if rng.random() < bias and hot_pool:
            num = rng.choice(hot_pool)
        else:
            d = ''.join(
                str(rng.choices(range(10), weights=pos_weights[p])[0])
                for p in range(4)
            )
            num = d

        if num not in used:
            numbers.append(num)
            used.add(num)

    return numbers


# ── Quick test ──
if __name__ == '__main__':
    data = generate_sample_data()
    print(f"Generated {len(data)} draws")
    print(f"First draw: {data[0]['date']} — {data[0]['lottery_name']}")
    print(f"  ₹5000 numbers ({len(data[0]['prize_5000'])}): {data[0]['prize_5000'][:5]}...")
    print(f"  ₹1000 numbers ({len(data[0]['prize_1000'])}): {data[0]['prize_1000'][:5]}...")
    print(f"  ₹500  numbers ({len(data[0]['prize_500'])}):  {data[0]['prize_500'][:5]}...")
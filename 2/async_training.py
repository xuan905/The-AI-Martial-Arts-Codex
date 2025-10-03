"""
async_training.py
異步函式練習
武俠比喻：同時修煉多門內功，效率倍增
"""

import asyncio
import random

async def train_skill(skill_name, duration):
    for i in range(duration):
        await asyncio.sleep(1)
        power = random.randint(10, 50)
        print(f"{skill_name} 修煉中，內力 +{power}")

async def main():
    # 同時修煉三門內功
    await asyncio.gather(
        train_skill("內功心法", 3),
        train_skill("劍法心法", 3),
        train_skill("拳法心法", 3)
    )

if __name__ == "__main__":
    asyncio.run(main())

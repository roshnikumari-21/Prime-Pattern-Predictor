# Presentation Content – Capstone Project (Semester 7)

**Title:** Neural Network Approaches to Prime Number Prediction and Failure Analysis
**Length:** 29 slides, about 15–18 minutes. Speaking notes are under each slide (they are also in the PowerPoint notes).

The story of the talk, in one line: *a neural network that looks accurate at spotting primes is usually just checking small factors; to really decide primality it needs depth, and when it fails, it fails in a way we can predict exactly.*

---

## 1. Title
Capstone Project, Semester 7 · NIT Jamshedpur logo · Department of Computer Science and Engineering, NIT Jamshedpur · B.Tech (2023-27)
**NEURAL NETWORK APPROACHES TO PRIME NUMBER PREDICTION AND FAILURE ANALYSIS**

## 2. Submitted by
Roshni Kumari (2023UGCS113), Hemanvitha Pullela (2023UGCS001) · Supervisor: Dr. Subrata Dutta, Assistant Professor, Dept. of Computer Science

## 3. Content
Introduction · Problem Definition · Motivation · Background · Key Idea: Depth · Evaluation Setup · Our Approach · Implementation · Results · Failure Analysis · Conclusion and Future Scope · References

## 4. Introduction
- A prime number has no divisors other than 1 and itself (2, 3, 5, 7, 11, …)
- Primes are the base of modern cryptography (RSA)
- Mathematically the problem is solved: Miller-Rabin and AKS give exact answers
- So our question is different: **what can a neural network actually learn about primes?**

*Say:* We are not trying to beat Miller-Rabin. Nobody can. We want to know what a network learns when we train it on primes, and what it needs to get it right every time.

## 5. Problem Definition
- **Input:** a whole number n → **Output:** prime or composite
- Network weights are **frozen** after training
- Two parts:
  1. Measure honestly how good learned models are
  2. Find a network that is **exact**, and explain why normal networks are not
- Why it is hard: primes look almost random in binary; and a normal network runs a fixed number of steps, while exact tests need more steps for bigger numbers

## 6. Motivation / Need
Big number: **93%** – accuracy of a "model" that always says *composite* (near 1 million). Its MCC is **0**.
- Only about 7% of numbers near 10⁶ are prime
- Published deep models report 99.4% recall but only ~27% precision
- Most papers skip simple baselines and hard test cases

*Say:* This one slide is why the whole project exists. High accuracy here can mean nothing at all.

## 7. Primality Tests
| Method | Idea | Exact? |
|---|---|---|
| Trial division | Divide by small primes 2, 3, 5, 7, … | Only if we go up to √n |
| Fermat test | Check 2ⁿ⁻¹ mod n = 1 | No – fooled by Carmichael numbers |
| Miller-Rabin | Stronger check on aᵈ, a²ᵈ, … mod n | Yes, with fixed bases in our range |
| AKS | Polynomial-time proof | Yes, but slow |

The heavy part of Fermat and Miller-Rabin is repeated squaring: about k squarings for a k-bit number, **each one depends on the previous one**.

## 8. Key Idea: Depth, Not Size
Left box – **Fixed-depth network:** same number of layers for every input → belongs to circuit class TC⁰ → cannot be an exact primality test (unless a big open problem is solved)
Right box – **Looped network:** one small block (a modular multiply) repeated O(k) times → this is exactly how Miller-Rabin works
Tagline: *Primality needs more steps, not more neurons.*

## 9. Evaluation Setup
- Labels from a sieve + deterministic Miller-Rabin, cross-checked with SymPy
- Metrics: precision, recall and **MCC** (0 for any trivial strategy, 1 only when perfect)
- Adversarial test sets:

| Set | What it is | Catches |
|---|---|---|
| Carmichael | Fools the Fermat test | Fermat-like shortcuts |
| Strong pseudoprimes | Fools Miller-Rabin base 2 | Single-base tests |
| Hard composites | p × q, both primes large | Small-factor sieves |
| Large semiprimes | RSA-like p × q | Crypto-style numbers |

## 10. Our Approach
Three tracks, same labels and tests, then a failure analysis:
- **Track A – Learned classifiers:** logistic regression and MLPs with more and more number features
- **Track B – Looped Miller-Rabin network:** frozen weights first, then learned blocks
- **Track C – Learned sieve (TorusNet):** sees only n, must find divisibility itself
- **Failure analysis:** every mistake of a trained predictor, recorded and explained

## 11. Track A: The Feature Ladder
Steps of the ladder: binary digits → + remainders (n mod p) → + divisibility flags for 16 / 64 / 256 / 1024 primes → + one Fermat test bit
- Same models on every step
- If accuracy only rises when we give more divisibility flags, the model is reading a sieve, not learning primes
- Also a big run: train on 1,000,000 numbers, test on the next 1,000,000

## 12. Track B: Looped Network
Figure: structure of the looped decider
- Built from three parts only: frozen linear maps, threshold gates, on/off gates
- Same weights in every loop → one weight set for any number size
- **30 parameters, all frozen**

## 13. Track B: Learned Arithmetic
| Step | Result |
|---|---|
| Recover hand-made weights with gradient descent | 3 of 5 runs exact |
| Learn whole (a × b) mod m in one pass | Failed (near chance) |
| Learn modular addition, loop it (8-bit) | 0 wrong of 2,796,159 |
| Same block at 16 bits | Failed – carry between digits |
| **Learn one digit + carry, loop over digits** | **0 wrong of 131,072, works at all sizes** |

*Say:* Each time something needed more depth, the fix was another loop, not a bigger block.

## 14. Track C: TorusNet
- n is turned into 2048 "clocks" with learnable speeds
- Each clock has an "alarm" that rings when n × speed is near a whole number
- If a clock's speed becomes k/p, its alarm rings on multiples of p → the model has found that prime
- Curriculum: start at N = 100, grow ~3× per stage up to 10⁶
- **Snapping:** once a clock is clearly working, set it exactly to k/p and freeze it

## 15. Implementation
- Python 3.11, PyTorch, NumPy, SymPy, Matplotlib, pytest (58 tests)
- GPU runs on Kaggle (NVIDIA T4), the rest on a laptop CPU
- Code: baselines + data · classifiers · looped network · learned blocks · TorusNet · failure analysis

## 16. Results: Baselines First
Chart: MCC of baselines on [10⁶, 1.2 × 10⁶)
- Dividing by just the 10 primes below 50 → 52% precision at full recall (about 2× the published deep model)
- Primes below 1000 → MCC 0.992
- Every learned result has to be read against this

## 17. A Normal Network Fails
Chart: MLP vs trial division vs looped network
- 808,449-parameter MLP: MCC **0.370**; trial division (10 primes): **0.904**
- At chance on every hard set
- Best score after the first epoch (0.599), then it memorised
- Gets worse on bigger numbers: 0.370 → 0.322

## 18. Results: Feature Ladder
Chart: overall MCC vs MCC on hard composites
- MCC climbs 0.59 → 0.98 as we add divisibility flags
- Hard composites stay at **0** the whole way
- No learned model beat trial division by primes below 10⁴ (0.988)
- With a Fermat bit: perfect 1.000, but 0.122 on strong pseudoprimes – it trusted the bit blindly

## 19. Results: 1M Train / 1M Test
Chart: plain vs prime-weighted loss
- Binary MLP learned to always say "composite": 92.96% accuracy, MCC 0
- Up-weighting primes: only MCC ≈ 0.27
- With 64 divisibility flags: MCC 0.842, still below trial division (0.972)

## 20. Results: Exact Networks
Big number: **0 errors**
| Bits | Tested | Wrong |
|---|---|---|
| 8 / 12 / 16 / 24 | 1,000 each | 0 |
| 16 (natural density) | 20,000 | 0 |
| 32 | 600 + all adversarial sets | 0 |
- Frozen network: 0 errors up to 64-bit tests
- 808,449 trained parameters → 0.370; 30 frozen parameters in a loop → 1.000

## 21. Results: Learned Sieve
Chart: TorusNet with and without snapping
- First run: found 114 of 168 primes below 1000 (5 by chance at start); MCC 0.754 at 10⁶
- Alarms were blurry: the clocks were close, not exact
- With snapping: **MCC 0.940** at 10⁶
- BitGRU (reads bits one by one) failed: MCC 0.359, memorised

## 22. Failure Analysis: One Rule Explains Everything
Chart: failure rate by number type
- Predictor: MLP with 24 bits + 64 divisibility flags (primes up to 311)
- 388,415 test numbers, 37,865 mistakes
- **Every** mistake: a composite with no prime factor ≤ 311
- Trial division by the same 64 primes makes the **same 37,865 mistakes**
- Never wrong on primes, even numbers or Carmichael numbers

## 23. Errors Grow With Size
Chart: wrong "prime" answers by bit length
- No mistakes below 313² = 97,969
- At 24 bits, 37.3% of numbers it calls prime are composite
- Hard-example mining with Miller-Rabin did not help (MCC stayed 0.798–0.801)
- For 99,221 = 313 × 317 all 64 flags are 0, exactly like a prime

## 24. Conclusion
- Fixed-depth networks only learn a small-prime sieve
- Depth fixes it: a looped network is exact, even with learned blocks
- A network can discover much of the sieve on its own (MCC 0.940)
- The failures of a learned model can be predicted exactly

## 25. Learnings
- Run baselines before models
- Use MCC, not accuracy, when one class is rare
- Build test cases that break shortcuts
- Check small blocks on every possible input
- Failed attempts (transformer multiply, BitGRU) pointed us to smaller blocks and loops
- Save results after every stage on long GPU runs

## 26. Future Scope
- **Faster arithmetic** → Montgomery reduction inside the network (6–15× expected)
- **Bigger numbers** → test learned blocks at 64 bits and beyond
- **Fully in-network** → move the last host-side steps into the network
- **Interpretability** → probe which features the classifiers really use
- **Full TorusNet run** → combine a learned sieve with a learned looped test
- **Wider failure analysis** → 256 divisibility features

## 27–28. References
Same 12 references as the report.

## 29. Thank You

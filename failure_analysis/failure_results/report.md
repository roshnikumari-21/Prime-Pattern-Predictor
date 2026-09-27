# Where the prime predictor fails

## Setup

- Numbers drawn from **[2, 2^24) = [2, 16,777,216)**.
- Model: MLP with 88,833 parameters. Input = the 24 binary digits of n + a flag "p divides n" for each of the first 64 primes (2..311).
- **Miller-Rabin (bases 2, 3, 5, 7; exact below 3.2x10^9) is used only for training and grading**: it labels the training numbers, balances them 50/50, and in each mining round finds numbers the model currently gets wrong so they can be added to training. It is never an input to the model and is never run when the model predicts.
- Answer key verified: Miller-Rabin agrees with a sieve on [0, 1,048,576) and with full trial division on all 388,415 test numbers (0 disagreements).
- Training: 300,000 balanced numbers, 8 epochs, then 3 Miller-Rabin mining rounds. Test numbers never appear in training.

### Effect of Miller-Rabin hard-example mining

Each row is the model scored on a *fresh* batch of random numbers (natural prime density) before that round's mistakes were added.

| round | MCC | precision | recall | composites called prime | primes called composite | mistakes added |
|---|---|---|---|---|---|---|
| 0 | 0.801 | 0.664 | 1.000 | 9,142 | 0 | 9,142 |
| 1 | 0.799 | 0.660 | 1.000 | 9,283 | 0 | 9,283 |
| 2 | 0.799 | 0.660 | 1.000 | 9,196 | 0 | 9,196 |
| 3 | 0.798 | 0.658 | 1.000 | 9,251 | 0 | - |

## Headline: natural-density random sample (297,393 numbers, 6.39% prime)

| method | accuracy | precision | recall | MCC | composites called prime | primes called composite |
|---|---|---|---|---|---|---|
| learned model | 0.9670 | 0.660 | 1.000 | 0.798 | 9,810 | 0 |
| sieve: trial division by the same 64 primes | 0.9670 | 0.660 | 1.000 | 0.798 | 9,810 | 0 |
| always 'composite' | 0.9361 | 0.000 | 0.000 | 0.000 | 0 | 19,011 |

Accuracy alone is misleading here: answering "composite" every time already scores 93.6%. Read MCC.

## Composites the model wrongly calls PRIME

Typical rate on the random sample: **3.52%** of composites are called prime. `x typical` = how many times more often this type fails than that. `sieve fail %` = what trial division by the model's own feature primes gets wrong on the same numbers; if the two columns track each other, the model has learned the sieve and nothing more.

| type of number | tested | model wrong | **model fail %** | sieve fail % | x typical | examples of failures |
|---|---|---|---|---|---|---|
| NO factor <= 311 (sieve blind spot) | 37,865 | 37,865 | **100.0%** | 100.0% | 28.4x | 97969=313^2, 5750473=349*16477, 9328661=1931*4831, 12309901=953*12917, 14761787=3673*4019, 16777207=4093*4099 |
| semiprime p*q, both > 311 | 37,365 | 37,365 | **100.0%** | 100.0% | 28.4x | 99221=313*317, 5850991=401*14591, 9403939=461*20399, 12353179=1987*6217, 14780791=1061*13931, 16777207=4093*4099 |
| smallest factor > 1000 | 26,220 | 26,220 | **100.0%** | 100.0% | 28.4x | 1018081=1009^2, 7298411=2551*2861, 10517911=3169*3319, 13067779=1021*12799, 15112649=2111*7159, 16777207=4093*4099 |
| balanced semiprime (RSA-like) | 31,460 | 30,672 | **97.5%** | 97.5% | 27.7x | 99221=313*317, 5559973=1123*4951, 9264083=1997*4639, 12316757=2069*5953, 14792369=2749*5381, 16777207=4093*4099 |
| prime square p^2 | 564 | 500 | **88.7%** | 88.7% | 25.2x | 97969=313^2, 954529=977^2, 2879809=1697^2, 6046681=2459^2, 10896601=3301^2, 16752649=4093^2 |
| perfect square (any) | 704 | 500 | **71.0%** | 71.0% | 20.2x | 97969=313^2, 954529=977^2, 2879809=1697^2, 6046681=2459^2, 10896601=3301^2, 16752649=4093^2 |
| strong pseudoprime base 2 | 210 | 128 | **61.0%** | 61.0% | 17.3x | 390937=313*1249, 1811573=389*4657, 4188889=431*9719, 7462001=911*8191, 11585293=2153*5381, 16773121=433*38737 |
| product of twin primes p(p+2) *(small sample)* | 19 | 11 | **57.9%** | 57.9% | 16.4x | 176399=419*421, 10575503=3251*3253, 13483583=3671*3673, 15444899=3929*3931, 16160399=4019*4021, 16744463=4091*4093 |
| semiprime p*q (any) | 84,409 | 37,365 | **44.3%** | 44.3% | 12.6x | 99221=313*317, 5850991=401*14591, 9403939=461*20399, 12353179=1987*6217, 14780791=1061*13931, 16777207=4093*4099 |
| Fermat pseudoprime base 2 | 944 | 275 | **29.1%** | 29.1% | 8.3x | 226801=337*673, 1809697=673*2689, 4101637=1013*4049, 7017193=937*7489, 11367137=2753*4129, 16773121=433*38737 |
| squarefree composite | 192,450 | 37,365 | **19.4%** | 19.4% | 5.5x | 99221=313*317, 5850991=401*14591, 9403939=461*20399, 12353179=1987*6217, 14780791=1061*13931, 16777207=4093*4099 |
| within 64 of a power of 2 | 739 | 1 | **0.1%** | 0.1% | 0.0x | 16777207=4093*4099 |
| 4 or more prime factors | 152,293 | 0 | **0.0%** | 0.0% | 0.0x | - |
| even composite | 151,087 | 0 | **0.0%** | 0.0% | 0.0x | - |
| smallest factor 3..7 | 82,458 | 0 | **0.0%** | 0.0% | 0.0x | - |
| exactly 3 prime factors | 74,226 | 0 | **0.0%** | 0.0% | 0.0x | - |
| smallest factor 11..311 | 40,082 | 0 | **0.0%** | 0.0% | 0.0x | - |
| composite < 1000 | 830 | 0 | **0.0%** | 0.0% | 0.0x | - |
| Carmichael number | 130 | 0 | **0.0%** | 0.0% | 0.0x | - |
| higher prime power p^k, k>=3 | 119 | 0 | **0.0%** | 0.0% | 0.0x | - |
| 2^k + 1 (composite) *(small sample)* | 18 | 0 | **0.0%** | 0.0% | 0.0x | - |
| 2^k - 1 (composite Mersenne) *(small sample)* | 16 | 0 | **0.0%** | 0.0% | 0.0x | - |

## Primes the model wrongly calls COMPOSITE

Typical rate on the random sample: **0.00%** of primes are called composite.

| type of number | tested | model wrong | **model fail %** | sieve fail % | x typical | examples of failures |
|---|---|---|---|---|---|---|
| prime = 1 mod 4 | 38,580 | 0 | **0.0%** | 0.0% | - | - |
| prime = 3 mod 4 | 38,342 | 0 | **0.0%** | 0.0% | - | - |
| twin prime | 13,308 | 0 | **0.0%** | 0.0% | - | - |
| Sophie Germain prime | 6,336 | 0 | **0.0%** | 0.0% | - | - |
| safe prime | 3,480 | 0 | **0.0%** | 0.0% | - | - |
| prime < 1000 | 168 | 0 | **0.0%** | 0.0% | - | - |
| within 64 of a power of 2 | 150 | 0 | **0.0%** | 0.0% | - | - |
| palindromic prime (base 10) | 71 | 0 | **0.0%** | 0.0% | - | - |
| small prime <= 311 (a feature prime) | 64 | 0 | **0.0%** | 0.0% | - | - |
| dense-binary prime (<= 1 zero-bit) | 38 | 0 | **0.0%** | 0.0% | - | - |
| sparse-binary prime (<= 3 one-bits) | 33 | 0 | **0.0%** | 0.0% | - | - |
| Mersenne prime 2^k - 1 *(small sample)* | 7 | 0 | **0.0%** | 0.0% | - | - |
| Fermat prime 2^(2^k) + 1 *(small sample)* | 5 | 0 | **0.0%** | 0.0% | - | - |

## By size

| bits | primes tested | primes missed % | composites tested | composites called prime % |
|---|---|---|---|---|
| 2 | 2 | 0.0% | 0 | - |
| 3 | 2 | 0.0% | 2 | 0.0% |
| 4 | 2 | 0.0% | 6 | 0.0% |
| 5 | 5 | 0.0% | 11 | 0.0% |
| 6 | 7 | 0.0% | 25 | 0.0% |
| 7 | 13 | 0.0% | 51 | 0.0% |
| 8 | 23 | 0.0% | 105 | 0.0% |
| 9 | 43 | 0.0% | 213 | 0.0% |
| 10 | 75 | 0.0% | 437 | 0.0% |
| 11 | 137 | 0.0% | 887 | 0.0% |
| 12 | 255 | 0.0% | 1,793 | 0.0% |
| 13 | 123 | 0.0% | 860 | 0.0% |
| 14 | 50 | 0.0% | 153 | 0.0% |
| 15 | 110 | 0.0% | 316 | 0.0% |
| 16 | 224 | 0.0% | 568 | 0.0% |
| 17 | 340 | 0.0% | 1,105 | 1.0% |
| 18 | 740 | 0.0% | 2,201 | 3.1% |
| 19 | 1,434 | 0.0% | 4,442 | 3.9% |
| 20 | 2,817 | 0.0% | 8,981 | 5.1% |
| 21 | 5,258 | 0.0% | 18,093 | 6.5% |
| 22 | 9,942 | 0.0% | 36,316 | 8.2% |
| 23 | 18,842 | 0.0% | 75,730 | 10.7% |
| 24 | 36,479 | 0.0% | 159,197 | 15.6% |

## By where the test number came from

| source | tested | wrong | fail % |
|---|---|---|---|
| random | 297,393 | 9,810 | 3.30% |
| small_numbers | 4,910 | 0 | 0.00% |
| pseudoprimes | 914 | 269 | 29.43% |
| prime_powers | 627 | 490 | 78.15% |
| special_forms | 19 | 0 | 0.00% |
| extra_primes | 57,256 | 0 | 0.00% |
| hard_semiprimes | 27,296 | 27,296 | 100.00% |

## The model's most confident mistakes

| n | truth | factorization | model P(prime) |
|---|---|---|---|
| 139,129 | composite | 373^2 | 0.9447 |
| 167,281 | composite | 409^2 | 0.9438 |
| 187,489 | composite | 433^2 | 0.9434 |
| 173,323 | composite | 353*491 | 0.9431 |
| 177,241 | composite | 421^2 | 0.9426 |
| 135,529 | composite | 313*433 | 0.9425 |
| 194,393 | composite | 349*557 | 0.9413 |
| 175,561 | composite | 419^2 | 0.9413 |
| 191,819 | composite | 433*443 | 0.9409 |
| 109,561 | composite | 331^2 | 0.9409 |
| 323,657 | composite | 317*1021 | 0.9408 |
| 241,001 | composite | 401*601 | 0.9408 |
| 124,609 | composite | 353^2 | 0.9375 |
| 537,289 | composite | 733^2 | 0.9366 |
| 124,573 | composite | 347*359 | 0.9355 |
| 176,399 | composite | 419*421 | 0.9354 |
| 147,431 | composite | 379*389 | 0.9353 |
| 128,881 | composite | 359^2 | 0.9336 |
| 120,409 | composite | 347^2 | 0.9334 |
| 172,327 | composite | 389*443 | 0.9325 |
| 134,689 | composite | 367^2 | 0.9321 |
| 146,689 | composite | 383^2 | 0.9321 |
| 158,579 | composite | 347*457 | 0.9319 |
| 104,927 | composite | 317*331 | 0.9313 |
| 269,677 | composite | 479*563 | 0.9311 |

Every misclassified number is listed in `failures.csv` (37,865 rows) with its factorization and all of its types.

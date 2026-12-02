"""
Genetic algorithm for the maintenance schedule problem (cédule de maintenance).

Encoding : 7 genes (one per unit), each gene is a 4-bit string = 4 intervals
           ("1" = in maintenance, "0" = not).
Fitness  : smallest net reserve over the 4 intervals (0 if any reserve < 0).
Operators: crossover and mutation work on whole 4-bit genes only, so every
           chromosome stays a valid schedule.
"""
import random

# ---------- Problem data ----------
CAPACITY = [20, 15, 35, 40, 15, 15, 10]      # MW per unit
DEMAND = [80, 90, 65, 70]                     # MW per interval
TOTAL_CAPACITY = sum(CAPACITY)                # 150 MW

# Allowed maintenance patterns per unit (from the slides)
TWO_INTERVALS = ["1100", "0110", "0011"]      # units 1 and 2
ONE_INTERVAL = ["1000", "0100", "0010", "0001"]  # units 3 to 7
OPTIONS = [TWO_INTERVALS, TWO_INTERVALS] + [ONE_INTERVAL] * 5

N_UNITS = len(CAPACITY)
N_INTERVALS = len(DEMAND)

# ---------- GA parameters ----------
POP_SIZE = 6 * N_UNITS        # rule of thumb from the slides: 6-7x number of variables
CROSSOVER_RATE = 0.8
MUTATION_RATE = 0.05          # per gene
GENERATIONS = 100
TOURNAMENT_SIZE = 3
ELITISM = 2


# ---------- Core functions ----------
def random_chromosome():
    return [random.choice(opts) for opts in OPTIONS]


def reserves(chromosome):
    """Net reserve for each interval."""
    result = []
    for t in range(N_INTERVALS):
        lost = sum(CAPACITY[u] for u in range(N_UNITS) if chromosome[u][t] == "1")
        result.append(TOTAL_CAPACITY - lost - DEMAND[t])
    return result


def fitness(chromosome):
    """Performance = smallest reserve; 0 if a reserve is negative."""
    return max(0, min(reserves(chromosome)))


def tournament(population, scores):
    contenders = random.sample(range(len(population)), TOURNAMENT_SIZE)
    best = max(contenders, key=lambda i: scores[i])
    return population[best]


def crossover(p1, p2):
    """Single-point crossover, cut point between genes."""
    if random.random() > CROSSOVER_RATE:
        return p1[:], p2[:]
    point = random.randint(1, N_UNITS - 1)
    return p1[:point] + p2[point:], p2[:point] + p1[point:]


def mutate(chromosome):
    """Replace a gene by another valid pattern for the same unit."""
    child = chromosome[:]
    for u in range(N_UNITS):
        if random.random() < MUTATION_RATE:
            choices = [o for o in OPTIONS[u] if o != child[u]]
            child[u] = random.choice(choices)
    return child


def run_ga(seed=None, verbose=True):
    if seed is not None:
        random.seed(seed)

    population = [random_chromosome() for _ in range(POP_SIZE)]
    best, best_score = None, -1

    for gen in range(GENERATIONS):
        scores = [fitness(c) for c in population]

        # track best
        i_best = max(range(POP_SIZE), key=lambda i: scores[i])
        if scores[i_best] > best_score:
            best, best_score = population[i_best][:], scores[i_best]

        if verbose and (gen % 10 == 0 or gen == GENERATIONS - 1):
            avg = sum(scores) / POP_SIZE
            print(f"Gen {gen:3d} | best = {best_score:2d} MW | avg = {avg:5.1f} MW")

        # elitism: keep the best individuals
        ranked = sorted(range(POP_SIZE), key=lambda i: scores[i], reverse=True)
        new_pop = [population[i][:] for i in ranked[:ELITISM]]

        # fill the rest with offspring
        while len(new_pop) < POP_SIZE:
            p1 = tournament(population, scores)
            p2 = tournament(population, scores)
            c1, c2 = crossover(p1, p2)
            new_pop.append(mutate(c1))
            if len(new_pop) < POP_SIZE:
                new_pop.append(mutate(c2))

        population = new_pop

    return best, best_score


def show(chromosome):
    print("Chromosome :", " ".join(chromosome))
    print("Reserves   :", reserves(chromosome), "MW")
    print("Fitness    :", fitness(chromosome), "MW")
    print()
    print("Unit | Capacity | Maintenance (intervals)")
    for u, gene in enumerate(chromosome):
        ivs = [str(t + 1) for t in range(N_INTERVALS) if gene[t] == "1"]
        print(f"  {u + 1}  |  {CAPACITY[u]:3d} MW  | {gene}  -> {', '.join(ivs)}")


if __name__ == "__main__":
    # Check with the example chromosome from the slides (expected fitness = 20)
    example = ["0110", "0011", "0001", "1000", "0100", "0010", "1000"]
    print("Slide example:", reserves(example), "-> fitness", fitness(example), "\n")

    best, score = run_ga(seed=42)
    print("\n=== Best schedule found ===")
    show(best)
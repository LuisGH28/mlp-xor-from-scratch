#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Multilayer Perceptron (MLP) for solving the XOR problem
using online backpropagation with momentum.

Author: Luis Ángel González Hernández
Date: February 2026

Notes:
- This implementation was developed by the author based on the classical
  backpropagation algorithm described in the literature (e.g., Bullinaria, 2009).
- A reference implementation in C (nn2.c) was used for guidance, and the logic
  was reimplemented in Python to ensure clarity, traceability, and extensibility.
- The code preserves C-style indexing (1-based) to facilitate comparison
  between implementations.
"""

import math
import random


NUMPAT = 4
NUMIN = 2
NUMHID = 20
NUMOUT = 1

def rando() -> float:
    # This is equivalent to (double)rand() / RAND_MAX in C
    return random.random()

def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))

def main() -> int:
    NumPattern = NUMPAT
    NumInput = NUMIN
    NumHidden = NUMHID
    NumOutput = NUMOUT

    eta = 0.5
    alpha = 0.9
    smallwt = 0.5

    # In nn2.c, srand() is not used, so rand() typically starts in a deterministic state.
    # To make the behavior reproducible here, we explicitly set a random seed.
    random.seed(1)

    # -----------------------------
    # Arrays
    # -----------------------------
    # Input[NUMPAT+1][NUMIN+1] = { 0, 0, 0,  0, 0, 0,  0, 1, 0,  0, 0, 1,  0, 1, 1 };
    Input = [[0.0 for _ in range(NumInput + 1)] for _ in range(NumPattern + 1)]
    Target = [[0.0 for _ in range(NumOutput + 1)] for _ in range(NumPattern + 1)]

 
    # p=1: (0,0)->0
    Input[1][1], Input[1][2] = 0.0, 0.0
    Target[1][1] = 0.0
    # p=2: (1,0)->1
    Input[2][1], Input[2][2] = 1.0, 0.0
    Target[2][1] = 1.0
    # p=3: (0,1)->1
    Input[3][1], Input[3][2] = 0.0, 1.0
    Target[3][1] = 1.0
    # p=4: (1,1)->0
    Input[4][1], Input[4][2] = 1.0, 1.0
    Target[4][1] = 0.0

    SumH = [[0.0 for _ in range(NumHidden + 1)] for _ in range(NumPattern + 1)]
    Hidden = [[0.0 for _ in range(NumHidden + 1)] for _ in range(NumPattern + 1)]
    WeightIH = [[0.0 for _ in range(NumHidden + 1)] for _ in range(NumInput + 1)]

    SumO = [[0.0 for _ in range(NumOutput + 1)] for _ in range(NumPattern + 1)]
    Output = [[0.0 for _ in range(NumOutput + 1)] for _ in range(NumPattern + 1)]
    WeightHO = [[0.0 for _ in range(NumOutput + 1)] for _ in range(NumHidden + 1)]

    DeltaO = [0.0 for _ in range(NumOutput + 1)]
    SumDOW = [0.0 for _ in range(NumHidden + 1)]
    DeltaH = [0.0 for _ in range(NumHidden + 1)]

    DeltaWeightIH = [[0.0 for _ in range(NumHidden + 1)] for _ in range(NumInput + 1)]
    DeltaWeightHO = [[0.0 for _ in range(NumOutput + 1)] for _ in range(NumHidden + 1)]

    ranpat = [0 for _ in range(NumPattern + 1)]

    # -----------------------------
    # Inicialization of weights
    # -----------------------------
    for j in range(1, NumHidden + 1):  # j = 1..NumHidden
        for i in range(0, NumInput + 1):  # i = 0..NumInput (include bias)
            DeltaWeightIH[i][j] = 0.0
            WeightIH[i][j] = 2.0 * (rando() - 0.5) * smallwt

    for k in range(1, NumOutput + 1):  # k = 1..NumOutput
        for j in range(0, NumHidden + 1):  # j = 0..NumHidden (include bias)
            DeltaWeightHO[j][k] = 0.0
            WeightHO[j][k] = 2.0 * (rando() - 0.5) * smallwt

    # -----------------------------
    # Training loop
    # -----------------------------
    epoch = 0
    for epoch in range(0, 100000):
        # randomize ranpat[]
        for p in range(1, NumPattern + 1):
            ranpat[p] = p
        for p in range(1, NumPattern + 1):
            np_ = p + int(rando() * (NumPattern + 1 - p))  # np = p + rando()*(...)
            op = ranpat[p]
            ranpat[p] = ranpat[np_]
            ranpat[np_] = op

        Error = 0.0

        for np_ in range(1, NumPattern + 1):  # np = 1..NumPattern
            p = ranpat[np_]

            # ---- Hidden activations ----
            for j in range(1, NumHidden + 1):
                SumH[p][j] = WeightIH[0][j]  # bias
                for i in range(1, NumInput + 1):
                    SumH[p][j] += Input[p][i] * WeightIH[i][j]
                Hidden[p][j] = sigmoid(-1.0 * (-SumH[p][j]))  # misma función; lo dejo explícito
                Hidden[p][j] = sigmoid(SumH[p][j])

            # ---- Output activations + error ----
            for k in range(1, NumOutput + 1):
                SumO[p][k] = WeightHO[0][k]  # bias
                for j in range(1, NumHidden + 1):
                    SumO[p][k] += Hidden[p][j] * WeightHO[j][k]

                Output[p][k] = sigmoid(SumO[p][k])  # Sigmoidal Outputs

                # SSE
                diff = Target[p][k] - Output[p][k]
                Error += 0.5 * diff * diff

                # DeltaO for Sigmoid + SSE
                DeltaO[k] = (Target[p][k] - Output[p][k]) * Output[p][k] * (1.0 - Output[p][k])

            # ---- Backprop to hidden ----
            for j in range(1, NumHidden + 1):
                SumDOW[j] = 0.0
                for k in range(1, NumOutput + 1):
                    SumDOW[j] += WeightHO[j][k] * DeltaO[k]
                DeltaH[j] = SumDOW[j] * Hidden[p][j] * (1.0 - Hidden[p][j])

            # ---- Update WeightIH ----
            for j in range(1, NumHidden + 1):
                DeltaWeightIH[0][j] = eta * DeltaH[j] + alpha * DeltaWeightIH[0][j]
                WeightIH[0][j] += DeltaWeightIH[0][j]
                for i in range(1, NumInput + 1):
                    DeltaWeightIH[i][j] = eta * Input[p][i] * DeltaH[j] + alpha * DeltaWeightIH[i][j]
                    WeightIH[i][j] += DeltaWeightIH[i][j]

            # ---- Update WeightHO ----
            for k in range(1, NumOutput + 1):
                DeltaWeightHO[0][k] = eta * DeltaO[k] + alpha * DeltaWeightHO[0][k]
                WeightHO[0][k] += DeltaWeightHO[0][k]
                for j in range(1, NumHidden + 1):
                    DeltaWeightHO[j][k] = eta * Hidden[p][j] * DeltaO[k] + alpha * DeltaWeightHO[j][k]
                    WeightHO[j][k] += DeltaWeightHO[j][k]

        if epoch % 100 == 0:
            print(f"\nEpoch {epoch:<5d} :   Error = {Error:f}", end="")

        if Error < 0.00004:
            break

    print(f"\n\nNETWORK DATA - EPOCH {epoch}\n")
    print("Pat\t", end="")
    for i in range(1, NumInput + 1):
        print(f"Input{i:<4d}\t", end="")
    for k in range(1, NumOutput + 1):
        print(f"Target{k:<4d}\tOutput{k:<4d}\t", end="")

    for p in range(1, NumPattern + 1):
        print(f"\n{p}\t", end="")
        for i in range(1, NumInput + 1):
            print(f"{Input[p][i]:f}\t", end="")
        for k in range(1, NumOutput + 1):
            print(f"{Target[p][k]:f}\t{Output[p][k]:f}\t", end="")

    return 1

if __name__ == "__main__":
    raise SystemExit(main())

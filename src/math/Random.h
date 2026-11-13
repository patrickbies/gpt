#pragma once

#include <random>

using namespace std;

class Random {
public:
    static mt19937& engine()
    {
        static mt19937 rng(42);
        
        return rng;
    }

    static void seed(uint32_t value)
    {
        engine().seed(value);
    }
};
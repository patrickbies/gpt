cmake -S . -B build     # one-time setup: creates the build/ folder
cmake --build build     # compile; run this after every change
./build/bpe             # run it
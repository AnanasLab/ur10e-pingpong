#!/bin/sh
set -eu
cd "$(dirname "$0")"
case "$(uname)" in
  Darwin) clang++ -O3 -std=c++17 -ffast-math -dynamiclib -o sim.dylib sim.cpp ;;
  *) c++ -O3 -std=c++17 -ffast-math -fPIC -shared -o sim.dylib sim.cpp ;;
esac

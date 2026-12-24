set -e
for key in TRI SIDE;do
nvcc -O3 -arch=sm_120 -D$key --shared -Xcompiler -fPIC stress.cu -o stress.so
sed 's|./sim.so|./stress.so|' cudaenv.py >stresslib.py
sed 's/cudaenv/stresslib/g' stress.py >runstress.py
echo $key
python -u runstress.py $key
done

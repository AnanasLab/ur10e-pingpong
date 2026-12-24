set -e
for key in 0.3f 0.6f;do
nvcc -O3 -arch=sm_120 -DWRIST=$key --shared -Xcompiler -fPIC weight.cu -o stress.so
sed 's|./sim.so|./stress.so|' cudaenv.py >stresslib.py
sed 's/cudaenv/stresslib/g' stress.py >runstress.py
echo $key
python -u runstress.py $key
done

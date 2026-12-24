"""Два мяча на одной вершине. Запуск рядом с corner_balance.py с NumPy и SciPy.

Дискретная модель качения, без деформации, проскальзывания и спина.
Регулятор и прогноз пересчитываются под каждый радиус. Остальные параметры
и последовательности случайных чисел общие. delay_ms уже включает задержку
исполнения, но ожидание первого кадра симулируется отдельно. Задержка
идеально известна регулятору. Варианты с толчком и большим шумом нужны,
чтобы оценить чувствительность к ошибкам модели и измерения.
"""
import csv
import sys
import math
import corner_balance as plant

def cases():
    for fps, delay in [(15,150), (30,150), (60,150), (15,100), (30,100), (60,100), (30,70), (60,70)]:
        for accel in (1, 2):
            yield plant.Case(fps=fps, delay_ms=delay, accel=accel)
    for fps, delay in [(15,150),(30,150),(60,150),(30,100),(60,100),(30,70),(60,70)]:
        for noise, kick in [(.50,0),(.25,10),(.50,10)]:
            yield plant.Case(fps=fps, delay_ms=delay, accel=2, noise_mm=noise, kick_mm_s=kick)
    yield plant.Case(fps=30,delay_ms=70,accel=0)

def main():
    out = csv.writer(sys.stdout,lineterminator="\n")
    out.writerow(["radius_mm","tau_ms","fps","delay_ms","sigma_mm","accel_m_s2",
                  "kick_mm_s","successes","trials"])
    for case in cases():
        for mm in [67,105]:
            plant.RADIUS=mm/1000
            plant.A,plant.B,plant.K=plant.controller()
            tau=math.sqrt((1+plant.SHELL)*plant.RADIUS/plant.G)
            n=plant.simulate(case,seed=98)
            out.writerow([mm,round(tau*1000,1),case.fps,case.delay_ms,case.noise_mm,
                          case.accel,case.kick_mm_s,n,plant.TRIALS])
            sys.stdout.flush()

if __name__=="__main__":
    main()

# after 15_final_eval and 20_gnn: rebuild the benchmark table (incl. GNN) and the benchmark figures
python -I scripts/11_benchmark_table.py final --refit400 > logs/bench.out 2>&1; head -n 14 logs/bench.out
python -I scripts/19_benchmark_plots.py > logs/benchmark_plots.out 2>&1; cat logs/benchmark_plots.out

import Pkg
Pkg.add("Plots")
Pkg.add("GR")
using Plots
gr()  # выбрать бэкенд
plot(sin, 0, 2π)

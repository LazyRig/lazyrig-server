cmake_minimum_required(VERSION 3.20)
project(LazyRigActivity LANGUAGES CXX)
add_library(lr_live_activity SHARED activity.cpp activity.def)
target_compile_features(lr_live_activity PRIVATE cxx_std_17)

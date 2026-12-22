cmake_minimum_required(VERSION 3.22)
project(SpatialLM_CPU LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(PCL_ROOT "D:/c_project/mes3d/mes3d/3rd/PCL_1_14_1" CACHE PATH "PCL Windows installation")
set(ORT "${CMAKE_CURRENT_SOURCE_DIR}/deps/ort")
set(ORT_BIN "${ORT}/runtimes/win-x64/native")
set(LLAMA "${CMAKE_CURRENT_SOURCE_DIR}/deps/llama")
add_executable(SpatialLM src/main.cpp src/cloud.cpp src/encoder.cpp src/decoder.cpp)
target_compile_options(SpatialLM PRIVATE /utf-8 /bigobj /MP /arch:AVX2)
# Match the Eigen allocator used in the Windows PCL 1.14.1 binaries.
target_compile_definitions(SpatialLM PRIVATE EIGEN_HAS_CXX17_OVERALIGN=0)
target_compile_definitions(SpatialLM PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN BOOST_ALL_NO_LIB)
target_include_directories(SpatialLM PRIVATE
    "${PCL_ROOT}/include/pcl-1.14" "${PCL_ROOT}/3rdParty/Eigen3/include/eigen3"
    "${PCL_ROOT}/3rdParty/Boost/include/boost-1_84" "${PCL_ROOT}/3rdParty/FLANN/include"
    "${ORT}/build/native/include" "${LLAMA}/include" "${LLAMA}/ggml/include")
target_link_directories(SpatialLM PRIVATE "${PCL_ROOT}/lib" "${PCL_ROOT}/3rdParty/Boost/lib"
    "${ORT_BIN}" "${LLAMA}-build/src/Release" "${LLAMA}-build/ggml/src/Release")
target_link_libraries(SpatialLM PRIVATE pcl_common pcl_io pcl_filters pcl_search pcl_kdtree
    onnxruntime llama ggml ggml-cpu ggml-base)
set_target_properties(SpatialLM PROPERTIES RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_CURRENT_SOURCE_DIR}/bin")
add_custom_command(TARGET SpatialLM POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_if_different
    "${ORT_BIN}/onnxruntime.dll" "$<TARGET_FILE_DIR:SpatialLM>")

add_executable(VerifyConv EXCLUDE_FROM_ALL tests/verify_conv.cpp src/encoder.cpp)
target_compile_options(VerifyConv PRIVATE /utf-8 /arch:AVX2)
target_compile_definitions(VerifyConv PRIVATE SPATIALLM_VERIFY_CONV NOMINMAX)
target_include_directories(VerifyConv PRIVATE src "${ORT}/build/native/include")
target_link_libraries(VerifyConv PRIVATE "${ORT_BIN}/onnxruntime.lib")
set_target_properties(VerifyConv PROPERTIES RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_CURRENT_SOURCE_DIR}/bin")
add_custom_command(TARGET VerifyConv POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_if_different
    "${ORT_BIN}/onnxruntime.dll" "$<TARGET_FILE_DIR:VerifyConv>")

# The library: static, or shared with -DBUILD_SHARED_LIBS=ON. It needs the mathematical library of C
# and no C++ library, so it is linked as C.
enable_language(C)
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

add_library(nppro src/capi.cpp)
add_library(nppro::nppro ALIAS nppro)
target_link_libraries(nppro PRIVATE $<BUILD_INTERFACE:nppro_core>)
target_compile_options(nppro PRIVATE -fno-exceptions -fno-rtti)
target_include_directories(nppro PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
set_target_properties(nppro PROPERTIES
  LINKER_LANGUAGE C
  CXX_VISIBILITY_PRESET hidden
  POSITION_INDEPENDENT_CODE ON
  VERSION ${PROJECT_VERSION}
  SOVERSION ${PROJECT_VERSION_MAJOR})
if(UNIX)
  target_link_libraries(nppro PUBLIC m)
endif()

# for find_package(nppro) and target_link_libraries(... nppro::nppro)
set(package ${CMAKE_INSTALL_LIBDIR}/cmake/nppro)
install(TARGETS nppro EXPORT nppro)
install(FILES include/nppro.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(EXPORT nppro NAMESPACE nppro:: FILE nppro-config.cmake DESTINATION ${package})
write_basic_package_version_file(nppro-config-version.cmake COMPATIBILITY SameMajorVersion)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/nppro-config-version.cmake DESTINATION ${package})

if(PROJECT_IS_TOP_LEVEL)
  include(CTest)  # -DBUILD_TESTING=OFF: only the library
  if(BUILD_TESTING)
    add_subdirectory(tests)
  endif()
endif()

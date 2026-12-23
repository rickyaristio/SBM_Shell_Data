#!/bin/bash
# Re-run the configure step EXACTLY like scripts/configure.sh (same env, same flags) but WITHOUT deleting the cache/build tree.
source /home/aristio/python_venv/sbm_gcc_Release/bin/activate
[ -f /opt/intel/oneapi/setvars.sh ] && . /opt/intel/oneapi/setvars.sh intel64 >/dev/null 2>&1
export KRATOS_SOURCE=/home/aristio/Software/Kratos/sbm
export KRATOS_BUILD="${KRATOS_SOURCE}/build"
export KRATOS_APP_DIR="${KRATOS_SOURCE}/applications"
export KRATOS_INSTALL_PYTHON_USING_LINKS=ON
export KRATOS_BUILD_TYPE=Release
export KRATOS_CPP_CONFIG_NAME=gcc_Release
export CC=gcc CXX=g++
export PYTHON_EXECUTABLE=python
export KRATOS_APPLICATIONS=
for app in LinearSolversApplication StructuralMechanicsApplication FluidDynamicsApplication IgaApplication ConstitutiveLawsApplication FSIApplication MappingApplication ConvectionDiffusionApplication MeshMovingApplication; do
  export KRATOS_APPLICATIONS="${KRATOS_APPLICATIONS}${KRATOS_APP_DIR}/${app};"
done
kratos_install_dir=$(python -c 'import site; print(site.getsitepackages()[0])')
echo "python: $(which python)  install dir: ${kratos_install_dir}"
cmake -H"${KRATOS_SOURCE}" -B"${KRATOS_BUILD}/${KRATOS_CPP_CONFIG_NAME}" \
  -DCMAKE_INSTALL_PREFIX="${kratos_install_dir}" -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DUSE_MPI=OFF -DUSE_EIGEN_MKL=ON -DUSE_EIGEN_FEAST=ON \
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DKRATOS_GENERATE_PYTHON_STUBS=ON -DPYTHON_EXECUTABLE="$(which python)"

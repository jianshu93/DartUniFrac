. /home/jiz322/scratch-new/software/DartUniFrac/setup_scripts/setup_nv_hpc_bins.sh

. /home/jiz322/scratch-new/software/DartUniFrac/scripts/enable_nv_compiler.sh

# reuse the same top-level LDFLAGS
# in order to find the right system shared libraries, etc.
export NV_LDFLAGS=${LDFLAGS}


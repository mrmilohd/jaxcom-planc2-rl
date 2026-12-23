#!/bin/bash
# Sourceable persistent JAX compilation cache environment (R9.3).
# Usage: source scripts/enable_compile_cache.sh [cache_dir]
export JAX_ENABLE_COMPILATION_CACHE=1
export JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0
export JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES=-1
export JAX_COMPILATION_CACHE_INCLUDE_METADATA_IN_KEY=0
export JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=all
if [ -n "$1" ]; then
  export JAX_COMPILATION_CACHE_DIR="$1"
elif [ -z "$JAX_COMPILATION_CACHE_DIR" ]; then
  if [ -d "$HOME/autoresearch/jaxspeed" ]; then
    export JAX_COMPILATION_CACHE_DIR="$HOME/autoresearch/jaxspeed/.jaxcache"
  else
    export JAX_COMPILATION_CACHE_DIR="${XDG_CACHE_HOME:-$HOME/.cache}/jaxcom/jax_cache"
  fi
fi
mkdir -p "$JAX_COMPILATION_CACHE_DIR"

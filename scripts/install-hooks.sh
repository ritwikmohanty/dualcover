#!/bin/sh
# Point git at the versioned hooks directory so the main-branch guard is active.
set -e
git config core.hooksPath scripts/hooks
chmod +x scripts/hooks/*
echo "Git hooks installed (core.hooksPath=scripts/hooks)."

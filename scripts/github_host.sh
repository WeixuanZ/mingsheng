#!/usr/bin/env bash
# Use github.com. If it does not answer, rewrite only this repository's
# package fetches to kkgithub.com. The rewrite is removed when GitHub answers again.
github_or_mirror() {
  local repo="$1"
  if curl -fsI --max-time 8 https://github.com >/dev/null 2>&1; then
    git -C "$repo" config --local --unset-all url.https://kkgithub.com/.insteadof >/dev/null 2>&1 || true
    echo "GitHub: github.com"
  else
    git -C "$repo" config --local url.https://kkgithub.com/.insteadOf https://github.com/
    echo "github.com did not answer. Public packages will come from kkgithub.com."
  fi
}

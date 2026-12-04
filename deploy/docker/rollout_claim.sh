# Sourced by the two workflows that change the production Crawl4AI Swarm service.
# Fleet maintenance owns the same named config in that Swarm.
rollout_claim_name=crawl4ai-rollout-maintenance
rollout_claim=

claim_rollout() {
  local holder=$1 output=$2 id current
  if id=$(printf '%s\n' "$holder" | timeout 20 docker config create --label "holder=$holder" "$rollout_claim_name" - 2>>"$output"); then
    [[ "$id" =~ ^[a-z0-9]+$ ]] || return 1
    rollout_claim=$id
    printf '%s\n' "$id" >>"$output"
  else
    current=$(timeout 20 docker config inspect --format '{{index .Spec.Labels "holder"}}' "$rollout_claim_name" 2>>"$output") || return 1
    [ -n "$current" ] && [ "$current" != "$holder" ] && return 3
    return 1
  fi
}

release_rollout() {
  timeout 20 docker config rm "$rollout_claim" >>"$1" 2>&1
}

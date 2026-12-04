# Sourced by the two workflows that change the production Crawl4AI Swarm service.
# Fleet maintenance owns the same named config in that Swarm.
rollout_claim_name=crawl4ai-rollout-maintenance
rollout_claim=
rollout_holder=
rollout_child_pid=

claim_rollout() {
  local holder=$1 output=$2 id reply inspected name current extra rc=0
  reply=$(printf '%s\n' "$holder" | timeout 20 docker config create --label "holder=$holder" "$rollout_claim_name" - 2>&1) || rc=$?
  printf '%s\n' "$reply" >>"$output"
  id=$reply
  if [ "$rc" != 0 ] || [[ ! "$id" =~ ^[a-z0-9]+$ ]]; then
    # A lost create reply can leave an immutable config for this exact attempt.
    inspected=$(timeout 20 docker config inspect --format '{{.ID}} {{.Spec.Name}} {{index .Spec.Labels "holder"}}' "$rollout_claim_name" 2>>"$output") || return 1
    [[ "$inspected" != *$'\n'* ]] || return 1
    read -r id name current extra <<<"$inspected"
    [[ "$id" =~ ^[a-z0-9]+$ && "$name" = "$rollout_claim_name" && -n "$current" && -z "$extra" ]] || return 1
    if [ "$current" != "$holder" ]; then
      [ "$rc" = 1 ] && [[ "$reply" == *'already exists' ]] && return 3
      return 1
    fi
  fi
  rollout_claim=$id rollout_holder=$holder
  printf '%s\n' "$id" >>"$output"
}

release_rollout() {
  local inspected
  [[ "$rollout_claim" =~ ^[a-z0-9]+$ ]] || return 1
  inspected=$(timeout 20 docker config inspect --format '{{.ID}} {{.Spec.Name}} {{index .Spec.Labels "holder"}}' "$rollout_claim" 2>>"$1") || return 1
  [ "$inspected" = "$rollout_claim $rollout_claim_name $rollout_holder" ] || return 1
  timeout 20 docker config rm "$rollout_claim" >>"$1" 2>&1
}

wait_rollout_child() {
  local status=0
  rollout_child_pid=$!
  wait "$rollout_child_pid" || status=$?
  rollout_child_pid=
  return "$status"
}

stop_rollout_child() {
  if [ -n "$rollout_child_pid" ]; then
    kill -TERM "$rollout_child_pid" 2>/dev/null || true
    wait "$rollout_child_pid" || true
  fi
}

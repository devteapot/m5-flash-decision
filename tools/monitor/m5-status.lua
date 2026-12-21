-- m5-status.lua — the m5-flash-decision observability section of
-- ~/.config/rex/init.lua on the Rex server (machine running the rex server).
--
-- This file is the committed copy of that section. To install or update it:
--   1. Append the marked section below to ~/.config/rex/init.lua (create the
--      file if absent; never clobber existing configuration).
--   2. Run: rex config check && rex config reload
--   3. Verify: rex do m5_status
--
-- The live section in init.lua is delimited by the markers
-- "=== m5-flash-decision observability: swarm status (start|end) ===".
--
-- Rex configuration for carlid.
--
-- The section between the M5 markers below was added by the
-- m5-flash-decision observability team (Rex swarm dashboard).
-- Append new configuration below the end marker; do not edit or remove
-- the marked section without updating tools/monitor/m5-status.lua too.

-- === m5-flash-decision observability: swarm status (start) ===
-- One-line swarm summary for the m5-flash-decision research swarm.
-- The action is named m5_status (underscore, not "m5.status"): Rex reserves
-- dotted action names for client and block-type actions and rejects dots in
-- rex.action names. Invoke with: rex do m5_status
local M5_ROOT = "/home/carlid/dev/m5-flash-decision"

-- Read a whole file, or nil when it cannot be read. Never raises.
local function m5_read_file(path)
  local ok, f = pcall(io.open, path, "r")
  if not ok or f == nil then return nil end
  local ok_read, data = pcall(function() return f:read("*a") end)
  pcall(function() f:close() end)
  if not ok_read then return nil end
  return data
end

local function m5_split_tsv(line)
  local fields = {}
  for field in (line .. "\t"):gmatch("(.-)\t") do
    fields[#fields + 1] = field
  end
  return fields
end

-- Best (lowest) val_nll in results-jev.tsv, over all rows with a numeric
-- val_nll — the same "best overall" the ledger pane (tools/monitor/ledger.py)
-- shows. Diagnostic/discard rows are included; see the status column of
-- results-jev.tsv for context. Never raises.
local function m5_best_val_nll()
  local data = m5_read_file(M5_ROOT .. "/results-jev.tsv")
  if data == nil then return nil end
  local best = nil
  for line in data:gmatch("[^\r\n]+") do
    local f = m5_split_tsv(line)
    local v = tonumber(f[2])
    if v ~= nil and f[1] ~= "commit" and (best == nil or v < best) then
      best = v
    end
  end
  return best
end

-- Active pool jobs: job files claimed by workers under pool/claimed/<worker>/.
-- Never raises.
local function m5_active_jobs()
  local ok, r = pcall(rex.exec,
    { "bash", "-c", "ls " .. M5_ROOT .. "/pool/claimed/*/*.json 2>/dev/null | wc -l" },
    { timeout = 5 })
  if not ok or r == nil or not r.ok then return nil end
  local n = r.stdout and r.stdout:match("%d+")
  return n and tonumber(n) or nil
end

-- Alert count: "## " entries in reviews/ALERTS.md. Never raises.
local function m5_alert_count()
  local data = m5_read_file(M5_ROOT .. "/reviews/ALERTS.md")
  if data == nil then return nil end
  local n = 0
  for line in data:gmatch("[^\r\n]+") do
    if line:match("^##%s") then n = n + 1 end
  end
  return n
end

rex.action{
  name = "m5_status",
  title = "M5 Swarm Status",
  description = "One-line m5-flash-decision swarm summary: best val_nll (results-jev.tsv), active pool jobs, alert count (reviews/ALERTS.md).",
  category = "M5",
  run = function(ctx, args)
    local best = m5_best_val_nll()
    local jobs = m5_active_jobs()
    local alerts = m5_alert_count()
    local function show(v)
      if v == nil then return "?" end
      return tostring(v)
    end
    return string.format("m5 swarm: best val_nll=%s | active jobs=%s | alerts=%s",
      show(best), show(jobs), show(alerts))
  end,
}

-- Key sequence: Ctrl+B, then S. No prior bindings existed (init.lua was
-- absent), so nothing collides. Note: once Ctrl+B starts a sequence it no
-- longer reaches the terminal by itself.
rex.bind("ctrl+b>s", "m5_status")
-- === m5-flash-decision observability: swarm status (end) ===

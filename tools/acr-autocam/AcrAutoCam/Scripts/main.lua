-- AcrAutoCam: programmatic untethered camera teleport, UI hide, time freeze, and screenshot helper for ACR.
--
-- Protocol (%LOCALAPPDATA%\AcrLauncher\autocam_cmd.txt -> autocam_ack.txt):
--   Line format in autocam_cmd.txt:  <seq> <VERB> [args...]
--   Line format in autocam_ack.txt:  <seq> <OK|ERR> <VERB> <key=val ...>
--
-- Strictly dormant during normal ACR play: if autocam_cmd.txt does not exist at mod load,
-- this script returns immediately without registering LoopAsync.
-- Uses strictly ONE LoopAsync (two LoopAsync calls in one mod can crash ACR).

local dir = (os.getenv("LOCALAPPDATA") or ".") .. "\\AcrLauncher\\"
local cmd_path = dir .. "autocam_cmd.txt"
local ack_path = dir .. "autocam_ack.txt"
local ack_tmp_path = dir .. "autocam_ack.txt.tmp"
local log_path = dir .. "autocam.log"

local function file_exists(path)
    local f = io.open(path, "r")
    if f then
        f:close()
        return true
    end
    return false
end

-- Dormant fast-path for normal play: no LoopAsync, no hooks, zero overhead.
if not file_exists(cmd_path) then
    return
end

local function log(msg)
    print("[AcrAutoCam] " .. msg .. "\n")
    local f = io.open(log_path, "a")
    if f then
        f:write(os.date("%Y-%m-%d %H:%M:%S ") .. msg .. "\n")
        f:close()
    end
end

local function valid(obj)
    if obj == nil then return false end
    local ok, v = pcall(function() return obj:IsValid() end)
    return ok and v == true
end

local function sanitize(s)
    if s == nil then return "nil" end
    local str = tostring(s)
    str = str:gsub("[\r\n]+", " ")
    str = str:gsub("%s+", "_")
    return str
end

local function write_ack(seq, status, verb, kv)
    local line = tostring(seq) .. " " .. status .. " " .. tostring(verb)
    if kv and kv ~= "" then
        line = line .. " " .. kv
    end
    local f = io.open(ack_tmp_path, "w")
    if f then
        f:write(line .. "\n")
        f:close()
        os.remove(ack_path)
        local ok = os.rename(ack_tmp_path, ack_path)
        if not ok then
            -- Fallback direct write if rename races with reader
            local f2 = io.open(ack_path, "w")
            if f2 then
                f2:write(line .. "\n")
                f2:close()
            end
            os.remove(ack_tmp_path)
        end
    else
        log("FAILED to open ack temp file: " .. ack_tmp_path)
    end
    log("ACK: " .. line)
end

local function read_cmd()
    local f = io.open(cmd_path, "r")
    if not f then return nil end
    local line = f:read("*l")
    f:close()
    if not line or line == "" then return nil end
    line = line:gsub("^%s+", ""):gsub("%s+$", "")
    local seq, rest = line:match("^(%d+)%s+(.+)$")
    if not seq then return nil end
    local verb, args = rest:match("^(%S+)%s*(.*)$")
    if not verb then return nil end
    return tonumber(seq), verb:upper(), args or ""
end

local function live(class_name)
    local res = {}
    pcall(function()
        for _, x in ipairs(FindAllOf(class_name) or {}) do
            if valid(x) then
                local fn = ""
                pcall(function() fn = x:GetFullName() end)
                if not fn:find("Default__", 1, true) and not fn:find("/Game/Data/Fsm/Templates/", 1, true) then
                    table.insert(res, x)
                end
            end
        end
    end)
    return res
end

local function short_name(obj)
    if not valid(obj) then return "nil" end
    local s = nil
    pcall(function() s = obj:GetFullName() end)
    if type(s) == "string" then
        return s:match("([^%.]+)$") or s
    end
    return tostring(obj)
end

local function get_pc_and_world()
    local race_pc = live("BC_RacePlayerController_C")[1]
    local pc = race_pc
    if not valid(pc) then
        for _, c in ipairs(live("PlayerController")) do
            pc = c
            break
        end
    end
    local world = nil
    if valid(pc) then
        pcall(function() world = pc:GetWorld() end)
    end
    return pc, world, race_pc
end

local function get_ksl()
    local o = StaticFindObject("/Script/Engine.Default__KismetSystemLibrary")
    if valid(o) then return o end
    return nil
end

local function get_gs()
    local o = StaticFindObject("/Script/Engine.Default__GameplayStatics")
    if valid(o) then return o end
    return nil
end

local function exec_console(world, pc, cmd)
    local ksl = get_ksl()
    if not valid(ksl) or not valid(world) then
        return false, "no_ksl_or_world"
    end
    local ok, err = pcall(function()
        ksl:ExecuteConsoleCommand(world, cmd, pc)
    end)
    return ok, ok and "ok" or tostring(err)
end

local function read_enum_num(obj, prop)
    if not valid(obj) then return nil end
    local ok, raw = pcall(function() return obj:GetPropertyValue(prop) end)
    if not ok or raw == nil then return nil end
    if type(raw) == "number" then return math.floor(raw + 0.5) end
    local ok2, s = pcall(function() return raw:ToString() end)
    local txt = ok2 and s or tostring(raw)
    local n = tonumber(txt)
    if n ~= nil then return math.floor(n + 0.5) end
    local d = txt:match("(%d+)")
    return d and tonumber(d) or nil
end

local function fmt_vec(v)
    if v == nil then return "nil" end
    local ok, s = pcall(function()
        return string.format("%.3f,%.3f,%.3f", v.X, v.Y, v.Z)
    end)
    return ok and s or "err"
end

local function fmt_rot(r)
    if r == nil then return "nil" end
    local ok, s = pcall(function()
        return string.format("%.3f,%.3f,%.3f", r.Pitch, r.Yaw, r.Roll)
    end)
    return ok and s or "err"
end

-- Session state bundled in a single table to keep top-level locals minimal.
local st = {
    last_seq = -1,
    busy = false,
    cam = nil,
    ss_comp = nil,
    last_pose = nil,
    photomode_fallback = false,
    initialized = false,
}

local function collapse_ui(pc)
    local hud_ok = false
    if valid(pc) then
        pcall(function()
            local hud = pc.MyHUD
            if valid(hud) then
                hud.bShowHUD = false
                hud_ok = true
            end
        end)
    end
    local collapsed = 0
    local still_visible = 0
    for _, w in ipairs(live("UserWidget")) do
        local ok_set = pcall(function() w:SetVisibility(2) end) -- 2 = Collapsed
        if ok_set then
            collapsed = collapsed + 1
        else
            local ok_hid = pcall(function() w:SetVisibility(1) end) -- 1 = Hidden
            if ok_hid then
                collapsed = collapsed + 1
            else
                still_visible = still_visible + 1
            end
        end
    end
    return hud_ok, collapsed, still_visible
end

local function is_stage_ready()
    local pc, world, race_pc = get_pc_and_world()
    if not valid(race_pc) or not valid(world) then
        return false, "no_race_pc"
    end
    local wname = short_name(world)
    local low = wname:lower()
    if #wname < 4 or low:find("mainmenu", 1, true) == 1 or low == "untitled" or low:find("transition", 1, true) == 1 then
        return false, "menu_world=" .. wname
    end
    local sp_client = #live("FSM_ServiceParkClient_C")
    local pre_game_gm = #live("FSM_PreGameGM_C")
    local init_pc = #live("FSM_InitPCClient_C")
    local init_gm = #live("FSM_InitGameGM_C")
    local pc_state = nil
    pcall(function()
        local prc = race_pc:GetPropertyValue("PlayerRaceConfiguration")
        pc_state = read_enum_num(prc, "State")
    end)
    if pre_game_gm > 0 and sp_client > 0 and init_pc == 0 and init_gm == 0 and pc_state == 3 then
        local sp_pos = "nil"
        for _, sp in ipairs(live("ServiceParkTargetPoint")) do
            local ok_l, loc = pcall(function() return sp:K2_GetActorLocation() end)
            if ok_l and loc then
                sp_pos = fmt_vec(loc)
                break
            end
        end
        local pawn_pos = "nil"
        pcall(function()
            local pawn = race_pc:K2_GetPawn()
            if valid(pawn) then pawn_pos = fmt_vec(pawn:K2_GetActorLocation()) end
        end)
        return true, string.format("world=%s pc_state=%d sp_pos=%s pawn_pos=%s", sanitize(wname), pc_state, sp_pos, pawn_pos)
    end
    return false, string.format("world=%s sp=%d pg=%d init_pc=%d init_gm=%d pc_state=%s",
        sanitize(wname), sp_client, pre_game_gm, init_pc, init_gm, tostring(pc_state))
end

local function teleport_actor(actor, loc, rot)
    if not valid(actor) then return false, "invalid_actor" end
    -- Prefer K2_TeleportTo (no FHitResult out-param quirks in UE4SS)
    local ok_tp, tp_res = pcall(function()
        return actor:K2_TeleportTo(loc, rot)
    end)
    if ok_tp and tp_res ~= false then
        return true, "K2_TeleportTo"
    end
    local ok_both = pcall(function()
        actor:K2_SetActorLocationAndRotation(loc, rot, false, {}, true)
    end)
    if ok_both then
        return true, "K2_SetActorLocationAndRotation"
    end
    local ok_l = pcall(function() actor:K2_SetActorLocation(loc, false, {}, true) end)
    local ok_r = pcall(function() actor:K2_SetActorRotation(rot, true) end)
    if ok_l and ok_r then
        return true, "K2_SetActorLoc+Rot"
    end
    return false, "teleport_failed"
end

local function set_pc_view_target(pc, target)
    if not valid(pc) or not valid(target) then return false, "invalid" end
    pcall(function() pc.bAutoManageActiveCameraTarget = false end)
    local ok, err = pcall(function()
        pc:SetViewTargetWithBlend(target, 0.0, 0, 0.0, false)
    end)
    if not ok then
        ok, err = pcall(function() pc:SetViewTarget(target) end)
    end
    return ok, ok and "ok" or tostring(err)
end

local function read_pose_kv(pc, id)
    local cam = st.cam
    local cam_loc, cam_rot, fov = "nil", "nil", "nil"
    if valid(cam) then
        pcall(function() cam_loc = fmt_vec(cam:K2_GetActorLocation()) end)
        pcall(function() cam_rot = fmt_rot(cam:K2_GetActorRotation()) end)
        pcall(function() fov = string.format("%.3f", cam.CameraComponent.FieldOfView) end)
    end
    local vt_name = "nil"
    local pc_loc = "nil"
    if valid(pc) then
        pcall(function() vt_name = short_name(pc:GetViewTarget()) end)
        pcall(function() pc_loc = fmt_vec(pc:K2_GetActorLocation()) end)
    end
    local pcm_loc, pcm_rot, pcm_fov = "nil", "nil", "nil"
    if valid(pc) then
        pcall(function()
            local pcm = pc.PlayerCameraManager
            if valid(pcm) then
                pcm_loc = fmt_vec(pcm:GetCameraLocation())
                pcm_rot = fmt_rot(pcm:GetCameraRotation())
                pcm_fov = string.format("%.3f", pcm:GetFOVAngle())
            end
        end)
    end
    local dilation = "nil"
    local gs = get_gs()
    if valid(gs) and valid(pc) then
        pcall(function() dilation = string.format("%.5f", gs:GetGlobalTimeDilation(pc:GetWorld())) end)
    end
    return string.format("id=%s loc=%s rot=%s fov=%s vt=%s pcm_loc=%s pcm_rot=%s pcm_fov=%s pc_loc=%s dilation=%s",
        sanitize(id), cam_loc, cam_rot, fov, sanitize(vt_name), pcm_loc, pcm_rot, pcm_fov, pc_loc, dilation)
end

local function handle_init(seq, args)
    local pc, world = get_pc_and_world()
    if not valid(pc) or not valid(world) then
        write_ack(seq, "ERR", "INIT", "reason=no_pc_or_world")
        return
    end
    local want_fulltex = args:find("fulltex=1", 1, true) ~= nil
    local dil_str = args:match("dil=([%d%.]+)")
    local target_dil = tonumber(dil_str) or 1.0
    local ok_mb = exec_console(world, pc, "r.MotionBlurQuality 0")
    local ok_dof = exec_console(world, pc, "r.DepthOfFieldQuality 0")
    exec_console(world, pc, "r.VSync 0")
    local ok_ft = false
    if want_fulltex then
        ok_ft = exec_console(world, pc, "r.Streaming.FullyLoadUsedTextures 1")
    end

    -- Default global time dilation to 1.0 so BC_CrowdSystemManager / BC_Crowd_C
    -- spectators populate and unhide after camera teleport; pass dil=0.0001 to freeze.
    local gs = get_gs()
    local ok_dil = false
    if valid(gs) then
        ok_dil = pcall(function() gs:SetGlobalTimeDilation(world, target_dil) end)
    end

    local hud_ok, collapsed, still_vis = collapse_ui(pc)

    -- Spawn untethered ACameraActor if not already spawned in this world.
    if not valid(st.cam) then
        local cam_cls = StaticFindObject("/Script/Engine.CameraActor")
        if valid(cam_cls) then
            local ok_sp, spawned = pcall(function()
                return world:SpawnActor(cam_cls, { X = 0.0, Y = 0.0, Z = 0.0 }, { Pitch = 0.0, Yaw = 0.0, Roll = 0.0 })
            end)
            if ok_sp and valid(spawned) then
                st.cam = spawned
            else
                log("SpawnActor CameraActor failed: " .. tostring(spawned))
            end
        else
            log("StaticFindObject /Script/Engine.CameraActor returned invalid")
        end
    end

    if not valid(st.cam) then
        write_ack(seq, "ERR", "INIT", "reason=spawn_camera_failed")
        return
    end

    pcall(function()
        local cc = st.cam.CameraComponent
        if valid(cc) then
            cc.bConstrainAspectRatio = false
            cc.bUsePawnControlRotation = false
        end
    end)

    -- Enable streaming source on PlayerController AND attempt attaching WorldPartitionStreamingSourceComponent to camera.
    local pc_ss_ok = false
    pcall(function()
        pc.bEnableStreamingSource = true
        pc.bStreamingSourceShouldActivate = true
        pc_ss_ok = true
    end)

    local ss_comp_ok = false
    if not valid(st.ss_comp) then
        local ss_cls = StaticFindObject("/Script/Engine.WorldPartitionStreamingSourceComponent")
        if valid(ss_cls) then
            local ok_ac, comp = pcall(function()
                return st.cam:AddComponentByClass(ss_cls, false, {
                    Rotation = { X = 0.0, Y = 0.0, Z = 0.0, W = 1.0 },
                    Translation = { X = 0.0, Y = 0.0, Z = 0.0 },
                    Scale3D = { X = 1.0, Y = 1.0, Z = 1.0 },
                }, false)
            end)
            if ok_ac and valid(comp) then
                st.ss_comp = comp
                pcall(function() comp.bStreamingSourceEnabled = true end)
                pcall(function() comp:EnableStreamingSource() end)
                pcall(function() comp:RegisterComponent() end)
                ss_comp_ok = true
            else
                log("AddComponentByClass WPStreamingSource failed: " .. tostring(comp))
            end
        else
            log("WorldPartitionStreamingSourceComponent class not found")
        end
    else
        ss_comp_ok = true
    end

    local vt_ok, vt_msg = set_pc_view_target(pc, st.cam)
    st.initialized = true
    local kv = string.format("cam=%s vt_ok=%s vt_msg=%s hud_ok=%s collapsed=%d vis_err=%d dil_ok=%s mb_ok=%s dof_ok=%s ft_ok=%s pc_ss=%s ss_comp=%s %s",
        sanitize(short_name(st.cam)), tostring(vt_ok), sanitize(vt_msg), tostring(hud_ok),
        collapsed, still_vis, tostring(ok_dil), tostring(ok_mb), tostring(ok_dof), tostring(ok_ft),
        tostring(pc_ss_ok), tostring(ss_comp_ok), read_pose_kv(pc, "init"))
    write_ack(seq, "OK", "INIT", kv)
end

local function handle_pose(seq, args)
    local id, xs, ys, zs, ps, yws, rs, fovs = args:match("^(%S+)%s+(%S+)%s+(%S+)%s+(%S+)%s+(%S+)%s+(%S+)%s+(%S+)%s+(%S+)$")
    if not id then
        write_ack(seq, "ERR", "POSE", "reason=bad_args")
        return
    end
    local x, y, z = tonumber(xs), tonumber(ys), tonumber(zs)
    local p, yw, r, fov = tonumber(ps), tonumber(yws), tonumber(rs), tonumber(fovs)
    if not (x and y and z and p and yw and r and fov) then
        write_ack(seq, "ERR", "POSE", "reason=nan_args")
        return
    end
    local pc = get_pc_and_world()
    if not valid(pc) or not valid(st.cam) then
        write_ack(seq, "ERR", "POSE", "reason=not_initialized")
        return
    end

    local loc = { X = x, Y = y, Z = z }
    local rot = { Pitch = p, Yaw = yw, Roll = r }
    local ok_cam, cam_method = teleport_actor(st.cam, loc, rot)
    pcall(function()
        local cc = st.cam.CameraComponent
        if valid(cc) then
            cc.FieldOfView = fov
            cc.bConstrainAspectRatio = false
        end
    end)

    -- Move streaming sources (PlayerController + optional WPStreamingSourceComponent on camera).
    local ok_pc, pc_method = teleport_actor(pc, loc, rot)
    pcall(function() pc:SetControlRotation(rot) end)
    pcall(function()
        pc.bEnableStreamingSource = true
        pc.bStreamingSourceShouldActivate = true
    end)
    if valid(st.ss_comp) then
        pcall(function() st.ss_comp.bStreamingSourceEnabled = true end)
        pcall(function() st.ss_comp:EnableStreamingSource() end)
    end

    local _, collapsed, still_vis = collapse_ui(pc)
    local vt_ok = set_pc_view_target(pc, st.cam)
    st.last_pose = { id = id, loc = loc, rot = rot, fov = fov }

    local kv = string.format("cam_ok=%s cam_m=%s pc_ok=%s pc_m=%s vt_ok=%s collapsed=%d vis_err=%d %s",
        tostring(ok_cam), sanitize(cam_method), tostring(ok_pc), sanitize(pc_method),
        tostring(vt_ok), collapsed, still_vis, read_pose_kv(pc, id))
    write_ack(seq, ok_cam and "OK" or "ERR", "POSE", kv)
end

local function handle_verify(seq, args)
    local id = args ~= "" and args:match("^(%S+)") or "verify"
    local pc = get_pc_and_world()
    if not valid(pc) then
        write_ack(seq, "ERR", "VERIFY", "reason=no_pc")
        return
    end
    -- Re-check UI and view target without moving the camera so we detect snapback truthfully.
    local hud_ok, collapsed, still_vis = collapse_ui(pc)
    local kv = string.format("hud_ok=%s collapsed=%d vis_err=%d %s",
        tostring(hud_ok), collapsed, still_vis, read_pose_kv(pc, id))
    write_ack(seq, "OK", "VERIFY", kv)
end

local function handle_snap(seq, args)
    local id, method, extra = args:match("^(%S+)%s+(%S+)%s*(.*)$")
    if not id or not method then
        write_ack(seq, "ERR", "SNAP", "reason=bad_args")
        return
    end
    local pc, world = get_pc_and_world()
    if not valid(pc) or not valid(world) then
        write_ack(seq, "ERR", "SNAP", "reason=no_pc_or_world")
        return
    end
    local m = method:lower()
    local ok, msg = false, "unknown_method"
    if m == "shot" then
        ok, msg = exec_console(world, pc, "SHOT")
    elseif m == "highres" then
        local res = (extra ~= "" and extra) or "1920x1080"
        ok, msg = exec_console(world, pc, "HighResShot " .. res)
    elseif m == "tools_coords" then
        local tu = StaticFindObject("/Script/acr.Default__ToolsUtilities")
        if valid(tu) and valid(st.cam) then
            local loc = st.cam:K2_GetActorLocation()
            local rot = st.cam:K2_GetActorRotation()
            ok, msg = pcall(function()
                tu:TakeScreenshotWithCoordinates(loc, rot)
            end)
            msg = ok and "ok" or tostring(msg)
        else
            msg = "no_tools_utilities"
        end
    elseif m == "tools_shot" then
        local tu = StaticFindObject("/Script/acr.Default__ToolsUtilities")
        if valid(tu) then
            local w, h = (extra or ""):match("^(%d+)[x%s]+(%d+)$")
            local rw, rh = tonumber(w) or 1920, tonumber(h) or 1080
            ok, msg = pcall(function()
                tu:TakeScreenshot(rw, rh)
            end)
            msg = ok and "ok" or tostring(msg)
        else
            msg = "no_tools_utilities"
        end
    end
    write_ack(seq, ok and "OK" or "ERR", "SNAP",
        string.format("id=%s method=%s ok=%s msg=%s", sanitize(id), sanitize(m), tostring(ok), sanitize(msg)))
end

local function handle_cmd(seq, args)
    local pc, world = get_pc_and_world()
    if not valid(pc) or not valid(world) then
        write_ack(seq, "ERR", "CMD", "reason=no_pc_or_world")
        return
    end
    local ok, msg = exec_console(world, pc, args)
    write_ack(seq, ok and "OK" or "ERR", "CMD", string.format("cmd=%s msg=%s", sanitize(args), sanitize(msg)))
end

local function handle_quit(seq)
    local pc, world = get_pc_and_world()
    write_ack(seq, "OK", "QUIT", "exiting=true")
    local ksl = get_ksl()
    local done = false
    if valid(ksl) and valid(world) and valid(pc) then
        done = pcall(function() ksl:QuitGame(world, pc, 0, false) end)
    end
    if not done and valid(world) and valid(pc) then
        exec_console(world, pc, "quit")
    end
end

local function process_command(seq, verb, args)
    if verb == "WAIT_READY" then
        local ready, info = is_stage_ready()
        if ready then
            st.last_seq = seq
            write_ack(seq, "OK", "WAIT_READY", info)
        end
        -- Do NOT advance last_seq until stage is actually ready.
        return
    end

    st.last_seq = seq
    if verb == "PING" then
        local pc, world = get_pc_and_world()
        local wname = valid(world) and short_name(world) or "nil"
        write_ack(seq, "OK", "PING", string.format("world=%s init=%s", sanitize(wname), tostring(st.initialized)))
    elseif verb == "INIT" then
        handle_init(seq, args)
    elseif verb == "POSE" then
        handle_pose(seq, args)
    elseif verb == "VERIFY" then
        handle_verify(seq, args)
    elseif verb == "SNAP" then
        handle_snap(seq, args)
    elseif verb == "CMD" then
        handle_cmd(seq, args)
    elseif verb == "QUIT" then
        handle_quit(seq)
    else
        write_ack(seq, "ERR", verb, "reason=unknown_verb")
    end
end

log("AcrAutoCam active (command file detected): " .. cmd_path)

-- Strictly ONE LoopAsync per mod (two LoopAsync calls crash ACR).
LoopAsync(200, function()
    if st.busy then return false end
    local seq, verb, args = read_cmd()
    if seq == nil or seq <= st.last_seq then
        return false
    end
    st.busy = true
    ExecuteInGameThread(function()
        local ok, err = pcall(process_command, seq, verb, args)
        if not ok then
            log("ERROR handling seq=" .. tostring(seq) .. " verb=" .. tostring(verb) .. ": " .. tostring(err))
            st.last_seq = seq
            write_ack(seq, "ERR", verb, "err=" .. sanitize(err))
        end
        st.busy = false
    end)
    return false
end)

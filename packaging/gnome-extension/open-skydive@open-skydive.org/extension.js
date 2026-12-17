import Gio from 'gi://Gio';
import { Extension } from 'resource:///org/gnome/shell/extensions/extension.js';

const IFACE_XML = `
<node>
  <interface name="org.openskydive.WindowBridge">
    <method name="ListWindows">
      <arg type="s" direction="out" name="windows_json"/>
    </method>
    <method name="FocusWindow">
      <arg type="u" direction="in" name="window_id"/>
      <arg type="b" direction="out" name="ok"/>
    </method>
    <method name="CloseWindow">
      <arg type="u" direction="in" name="window_id"/>
      <arg type="b" direction="out" name="ok"/>
    </method>
    <method name="MinimizeWindow">
      <arg type="u" direction="in" name="window_id"/>
      <arg type="b" direction="out" name="ok"/>
    </method>
    <method name="MaximizeWindow">
      <arg type="u" direction="in" name="window_id"/>
      <arg type="b" direction="out" name="ok"/>
    </method>
  </interface>
</node>`;

class WindowBridgeService {
    _findWindow(id) {
        const actors = global.get_window_actors();
        for (const actor of actors) {
            const win = actor.get_meta_window();
            if (win && win.get_id() === id) {
                return win;
            }
        }
        return null;
    }

    ListWindows() {
        const list = [];
        const actors = global.get_window_actors();
        for (const actor of actors) {
            const win = actor.get_meta_window();
            if (!win || win.is_skip_taskbar()) continue;
            const rect = win.get_frame_rect();
            list.push({
                id: win.get_id(),
                title: win.get_title() || '',
                wm_class: win.get_wm_class() || '',
                pid: win.get_pid(),
                focused: win.has_focus(),
                minimized: win.minimized,
                x: rect.x,
                y: rect.y,
                width: rect.width,
                height: rect.height,
            });
        }
        return JSON.stringify(list);
    }

    FocusWindow(id) {
        const win = this._findWindow(id);
        if (!win) return false;
        const ws = win.get_workspace();
        if (ws) ws.activate(global.get_current_time());
        win.unminimize();
        win.activate(global.get_current_time());
        return true;
    }

    CloseWindow(id) {
        const win = this._findWindow(id);
        if (!win) return false;
        win.delete(global.get_current_time());
        return true;
    }

    MinimizeWindow(id) {
        const win = this._findWindow(id);
        if (!win) return false;
        win.minimize();
        return true;
    }

    MaximizeWindow(id) {
        const win = this._findWindow(id);
        if (!win) return false;
        win.maximize(3); // Meta.MaximizeFlags.BOTH
        return true;
    }
}

export default class OpenSkydiveExtension extends Extension {
    enable() {
        this._service = new WindowBridgeService();
        this._dbus = Gio.DBusExportedObject.wrapJSObject(IFACE_XML, this._service);
        this._dbus.export(Gio.DBus.session, '/org/openskydive/WindowBridge');
        this._ownerId = Gio.bus_own_name_on_connection(
            Gio.DBus.session,
            'org.openskydive.WindowBridge',
            Gio.BusNameOwnerFlags.NONE,
            null,
            null
        );
    }

    disable() {
        if (this._ownerId) {
            Gio.bus_unown_name(this._ownerId);
            this._ownerId = null;
        }
        if (this._dbus) {
            this._dbus.unexport();
            this._dbus = null;
        }
        this._service = null;
    }
}

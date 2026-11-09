"""Start Qt in a controlled environment before importing imaging/rendering libraries."""
import faulthandler
import os
import sys
from pathlib import Path


def configure_platform(environ=None, platform=None):
    """Use X11/XWayland for the native-window VTK Qt widgets on Linux.

    Run before QApplication creation. Preserve explicit headless/test backends
    and other platforms. Without DISPLAY, Qt may still use Wayland for 2D;
    require_vtk_platform then prevents unsafe native VTK window creation.
    """
    environ = os.environ if environ is None else environ
    platform = sys.platform if platform is None else platform
    requested = environ.get('QT_QPA_PLATFORM', '').strip()
    if (platform.startswith('linux') and environ.get('DISPLAY')
            and (not requested or requested.lower().startswith('wayland'))):
        environ['QT_QPA_PLATFORM'] = 'xcb'
        return True
    return False


def require_vtk_platform():
    """Reject incompatible Qt backends BEFORE VTK creates a native window.

    A Wayland surface handle is not an X11 Window ID. Native X/VTK errors can
    terminate the process, so catching Python exceptions after Initialize is
    too late. Check the actual backend, including command-line overrides.
    """
    if not sys.platform.startswith('linux'):
        return
    from PySide6 import QtGui
    app = QtGui.QGuiApplication.instance()
    backend = app.platformName().lower() if app is not None else 'not initialized'
    if backend != 'xcb':
        raise RuntimeError(
            f'Embedded 3D is unavailable with Qt backend "{backend}". '
            'Use X11/XWayland and restart with '
            'QT_QPA_PLATFORM=xcb bash Interface/launch.sh. '
            '2D viewing and scan preparation remain available.')


def main():
    faulthandler.enable()
    if configure_platform():
        print('[Heart CT] Using xcb (X11/XWayland) for native VTK windows.',flush=True)
    # Scope these settings to this application; do not load a system Qt theme
    # or plugins exported by another Qt installation into the PySide runtime.
    for key in ('QT_PLUGIN_PATH','QT_QPA_PLATFORM_PLUGIN_PATH','QT_STYLE_OVERRIDE',
                'QT_QPA_PLATFORMTHEME'):
        os.environ.pop(key,None)
    os.environ['QT_STYLE_OVERRIDE'] = 'Fusion'
    os.environ['QT_QPA_PLATFORMTHEME'] = 'generic'
    os.environ['QT_API'] = 'pyside6'

    from PySide6 import QtCore, QtWidgets
    plugins = QtCore.QLibraryInfo.path(QtCore.QLibraryInfo.LibraryPath.PluginsPath)
    if Path(plugins).is_dir():
        os.environ['QT_PLUGIN_PATH'] = plugins
        os.environ['QT_QPA_PLATFORM_PLUGIN_PATH'] = str(Path(plugins)/'platforms')
        QtCore.QCoreApplication.setLibraryPaths([plugins])

    print(f'[Heart CT] Initializing Qt {QtCore.qVersion()}…',flush=True)
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication(sys.argv)
    app.setStyle('Fusion')
    print(f'[Heart CT] Qt ready ({app.platformName()}).',flush=True)

    if '--check-qt' in sys.argv:
        sample = QtWidgets.QLabel('Heart CT — Qt startup check passed')
        sample.setWindowTitle('Heart CT · Startup check')
        sample.setMinimumSize(420,100)
        sample.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        sample.show()
        QtCore.QTimer.singleShot(1000,app.quit)
        return app.exec()

    # QApplication now exists before SimpleITK, Matplotlib, SVG icons or VTK
    # can initialize additional native libraries.
    from ct_viewer import Viewer
    window = Viewer()
    window.show()
    print('[Heart CT] Viewer ready.',flush=True)
    if '--demo' in sys.argv:
        window.start_load(demo=True)
    if '--smoke-test' in sys.argv:
        QtCore.QTimer.singleShot(300,app.quit)
    return app.exec()


if __name__ == '__main__':
    raise SystemExit(main())

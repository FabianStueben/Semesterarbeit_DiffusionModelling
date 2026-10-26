"""Start Qt in a controlled environment before importing imaging/rendering libraries."""
import faulthandler
import os
import sys
from pathlib import Path


def main():
    faulthandler.enable()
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

#import <Foundation/Foundation.h>
#include <Python.h>
#include <unistd.h>

// Embed the project's interpreter so Cocoa, Finder and the menu bar all see
// the Solbreaker bundle. Child processes must use the regular venv executable.
int main(int argc, char **argv) {
    @autoreleasepool {
        NSString *root = [NSBundle.mainBundle objectForInfoDictionaryKey:@"SolbreakerProject"];
        if (!root || chdir(root.fileSystemRepresentation) != 0) {
            fputs("Open launch-gui.command from the Solbreaker project to rebuild this app.\n", stderr);
            return 1;
        }
        const char *python = [root stringByAppendingPathComponent:@".venv/bin/python"].fileSystemRepresentation;
        NSString *path = NSProcessInfo.processInfo.environment[@"PATH"] ?: @"/usr/bin:/bin";
        path = [path stringByAppendingFormat:@":/opt/homebrew/bin:/usr/local/bin:%@/.cargo/bin", NSHomeDirectory()];
        setenv("PATH", path.fileSystemRepresentation, 1);

        char **arguments = calloc((size_t)argc + 4, sizeof(char *));
        if (!arguments) return 1;
        arguments[0] = (char *)python;
        arguments[1] = "-m";
        arguments[2] = "solbreaker";
        arguments[3] = "gui";
        for (int i = 1; i < argc; ++i) arguments[i + 3] = argv[i];

        PyConfig config;
        PyConfig_InitPythonConfig(&config);
        PyStatus status = PyConfig_SetBytesString(&config, &config.executable, python);
        if (!PyStatus_Exception(status))
            status = PyConfig_SetBytesArgv(&config, argc + 3, arguments);
        if (!PyStatus_Exception(status)) status = Py_InitializeFromConfig(&config);
        PyConfig_Clear(&config);
        free(arguments);
        if (PyStatus_Exception(status)) Py_ExitStatusException(status);
        return Py_RunMain();
    }
}

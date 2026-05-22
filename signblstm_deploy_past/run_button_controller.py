import os
import sys


def main() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    svc_dir = os.path.join(here, "bluetooth_service")
    sys.path.insert(0, svc_dir)

    import button_controller  # type: ignore

    button_controller.main()


if __name__ == "__main__":
    main()

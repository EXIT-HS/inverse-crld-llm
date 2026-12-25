import sys
import run3


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    DATA, OUT = args[0], args[1]
    for st in args[2:]:
        run3.work(DATA, OUT, st)


if __name__ == '__main__':
    main()

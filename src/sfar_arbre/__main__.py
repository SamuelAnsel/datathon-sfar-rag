"""``python -m sfar_arbre …`` : équivalent de la commande ``sfar-arbre`` (utile si ~/.local/bin n'est pas dans le PATH)."""

from sfar_arbre.cli import main

raise SystemExit(main())

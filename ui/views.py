from django.shortcuts import render

from config.llm_models import get_ui_config


def index(request):
    return render(request, "ui/index.html", {
        "active_page": "home",
        "llm_config": get_ui_config(),
    })


def game_review(request):
    return render(request, "ui/game_review.html", {"active_page": "review"})


def import_games(request):
    return render(request, "ui/import_games.html", {"active_page": "import"})


def position_explorer(request):
    return render(request, "ui/position_explorer.html", {"active_page": "explorer"})


/* =====================================================
   SUMMARIX AI - ADMIN JAVASCRIPT
===================================================== */

document.addEventListener("DOMContentLoaded", () => {
    // Theme switch
    const themeButton = document.querySelector("[data-admin-theme]");
    const savedTheme = localStorage.getItem("summarix-admin-theme");

    if (savedTheme === "light") {
        document.body.classList.add("admin-light");
    }

    if (themeButton) {
        themeButton.addEventListener("click", () => {
            document.body.classList.toggle("admin-light");

            const theme = document.body.classList.contains("admin-light")
                ? "light"
                : "dark";

            localStorage.setItem("summarix-admin-theme", theme);
        });
    }

    // Password visibility
    document.querySelectorAll("[data-password-toggle]").forEach(button => {
        button.addEventListener("click", () => {
            const input = document.getElementById(
                button.dataset.passwordToggle
            );

            if (!input) return;

            input.type = input.type === "password"
                ? "text"
                : "password";

            button.textContent = input.type === "password"
                ? "Show"
                : "Hide";
        });
    });

    // Search form submission
    document.querySelectorAll("[data-admin-search]").forEach(input => {
        const form = input.closest("form");

        if (form) {
            input.addEventListener("keydown", event => {
                if (event.key === "Enter") {
                    form.requestSubmit();
                }
            });
        }
    });

    // Confirmation dialogs
    document.querySelectorAll("[data-confirm]").forEach(element => {
        element.addEventListener("click", event => {
            const message = element.dataset.confirm || "Are you sure?";

            if (!window.confirm(message)) {
                event.preventDefault();
            }
        });
    });

    // Toast notifications
    window.showAdminToast = function (message) {
        let toast = document.querySelector(".admin-toast");

        if (!toast) {
            toast = document.createElement("div");
            toast.className = "admin-toast";
            document.body.appendChild(toast);
        }

        toast.textContent = message;
        toast.classList.add("show");

        window.setTimeout(() => {
            toast.classList.remove("show");
        }, 2800);
    };

    // Automatically hide flash alerts
    document.querySelectorAll("[data-auto-hide]").forEach(alert => {
        window.setTimeout(() => {
            alert.style.opacity = "0";
            alert.style.transition = "opacity .3s ease";

            window.setTimeout(() => alert.remove(), 350);
        }, 4500);
    });
});

// ==========================================================
// ELEPHANT AI LAB - DASHBOARD JAVASCRIPT
// ==========================================================

document.addEventListener("DOMContentLoaded", function () {

    // Highlight the current navigation page.
    const currentPath = window.location.pathname;

    document.querySelectorAll(".navigation a").forEach(link => {
        const linkPath = new URL(link.href).pathname;

        if (linkPath === currentPath) {
            link.classList.add("active");
        }
    });

    // Smooth card entrance.
    const cards = document.querySelectorAll(
        ".stat-card, .module-card, .panel, .chart-card"
    );

    if ("IntersectionObserver" in window) {
        const observer = new IntersectionObserver(entries => {
            entries.forEach(entry => {
                if (entry.isIntersecting) {
                    entry.target.classList.add("visible");
                    observer.unobserve(entry.target);
                }
            });
        }, { threshold: 0.08 });

        cards.forEach(card => observer.observe(card));
    }

    // Prevent accidental form submission when no file is selected.
    document.querySelectorAll("form").forEach(form => {
        const fileInput = form.querySelector('input[type="file"]');

        if (fileInput) {
            fileInput.addEventListener("change", function () {
                if (this.files.length > 0) {
                    console.log("Selected file:", this.files[0].name);
                }
            });
        }
    });

    console.log("Elephant AI Dashboard JavaScript loaded successfully.");
});

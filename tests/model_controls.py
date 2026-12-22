"""Drive the Settings section switch at either side of the mobile breakpoint."""
from playwright.sync_api import expect


def model_section(page, name):
    form = page.locator('#model-form')
    picker = form.locator('[data-model-section]')
    if picker.is_visible():
        picker.select_option(name)
        expect(picker).to_have_value(name)
    else:
        tab = form.locator(f'[data-settings-tab="{name}"]')
        tab.click()
        expect(tab).to_have_attribute('aria-selected', 'true')
    expect(form.locator(f'[data-settings-section="{name}"]')).to_be_visible()

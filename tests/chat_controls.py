"""Follow the production Chat toolbar and compact layout through visible controls."""
from playwright.sync_api import expect


def chat_action(page, control):
    direct = page.locator('#' + control)
    if direct.is_visible():
        direct.click()
        return
    page.locator('#chat-more').click()
    choice = page.locator(f'#chat-more-dialog [data-chat-action="{control}"]')
    expect(choice).to_be_visible()
    choice.click()
    expect(page.locator('#chat-more-dialog')).to_be_hidden()


def chat_choice(page, field, value):
    select = page.locator('#chat-' + field)
    if select.is_visible():
        select.select_option(value)
    else:
        page.locator('#chat-setup').click()
        choices = page.locator(f'#setup-{field}s button')
        item = next(button for button in choices.all() if button.get_attribute('value') == value)
        item.click()
        expect(item).to_have_attribute('aria-pressed', 'true')
        page.locator('#chat-apply').click()
        expect(page.locator('#chat-setup-dialog')).to_be_hidden()
    expect(select).to_have_value(value)

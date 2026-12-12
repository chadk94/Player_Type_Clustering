# Tabs minutes comparison 0.4.0

The connector reads the signed-in TabsNBA projections page in the background while
the props dashboard is open in Chrome. It reads the displayed rotation, OUT labels,
stat totals, slate date, publication time and scenario. It never changes saved plays
or minutes.

## Set up

1. Use Chrome 116 or later. For an existing install, open Manage Extensions and
   click **Reload** on **Tabs minutes comparison**. For a first installation, use
   Developer mode and **Load unpacked** on this folder.
2. Stay signed in to TabsNBA in that Chrome profile. Refresh the props dashboard
   and select **TabsNBA minutes comparison → Browser connection**.
3. Look for **Connected · Background sync** and the source publication time.
   No separate TabsNBA tab or toolbar click is required for background sync.

The dashboard checks every 30 seconds. The hidden page is reused for up to five
minutes and released after two minutes without requests. A manual refresh checks
the current table. Only TabsNBA can publish newer numbers.

## Scenarios and fallback

For a specific If/Then scenario, open TabsNBA Projections, choose the scenario and
click the extension there. **ON** marks the selected tab. Keep that tab open while
using the scenario. The reader restores the original view after reading the full
projection table. Use All games, no filters, no personal edits and Showdown CPT off
for full coverage. Click the extension on the props dashboard to return to automatic
sync. Closing a selected custom scenario retains its saved comparison for the slate
until you reconnect or resume automatic sync.

If Chrome or TabsNBA blocks embedded access, the connector can use one existing
Projections tab automatically. With multiple tabs, explicitly select one. If the
session expired, sign in to TabsNBA again. CSV upload is also available.

## Freshness and privacy

- Only a verified update within two hours can pass the minutes and stat checks.
  Each team's last validated rotation remains saved in the dashboard browser
  for that date and opponent. An older or partial reply cannot overwrite a newer
  complete rotation.
- If your first read comes late, you can explicitly use a complete same-day
  publication up to 12 hours old as saved minutes. The original timestamp stays
  visible. Live checks remain pending until a fresh publication arrives.
- Access is limited to the projections page on app.tabsnba.com and the dashboard
  at cktest2.streamlit.app. Chrome's offscreen document loads the normal site.
  No cookies, credentials, hidden data, downloads or browsing history are read.
- The extension keeps the chosen tab ID and custom scenario slate date in
  Chrome session storage. The dashboard stores validated backups in local storage
  and uses them in the private Streamlit session. No data is committed to the repo.
  Disable the extension to stop the connection.

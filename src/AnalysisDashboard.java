import javax.swing.*;
import javax.swing.border.EmptyBorder;
import javax.swing.table.DefaultTableModel;
import java.awt.*;
import java.io.File;
import java.text.DecimalFormat;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;

import weka.classifiers.trees.RandomForest;
import weka.core.Instance;
import weka.core.Instances;
import weka.core.converters.CSVLoader;

/** Analytics dashboard for the existing WEKA credit-card fraud project. */
public class AnalysisDashboard extends JFrame {
    private static final Color BG = new Color(5, 10, 25);
    private static final Color PANEL = new Color(12, 24, 43);
    private static final Color PANEL_ALT = new Color(15, 31, 53);
    private static final Color BORDER = new Color(28, 67, 103);
    private static final Color BLUE = new Color(35, 150, 245);
    private static final Color CYAN = new Color(72, 195, 240);
    private static final Color RED = new Color(238, 55, 78);
    private static final Color ORANGE = new Color(245, 170, 55);
    private static final Color GREEN = new Color(35, 195, 125);
    private static final Color TEXT = new Color(235, 242, 252);
    private static final Color MUTED = new Color(160, 178, 202);
    private static final DecimalFormat MONEY = new DecimalFormat("#,##0.00");

    private int fraudCount, genuineCount, amountIndex = -1, classIndex;
    private double fraudAmount, genuineAmount;
    private Instances allData;
    private final List<RiskRow> highRiskRows = new ArrayList<>();

    public AnalysisDashboard(File csv, RandomForest model, Instances testData,
                             int tp, int fp, int tn, int fn) {
        setTitle("Credit Card Fraud - Analytics Dashboard");
        setDefaultCloseOperation(JFrame.DISPOSE_ON_CLOSE);
        setSize(1280, 850);
        setMinimumSize(new Dimension(1000, 700));
        setLocationRelativeTo(null);
        getContentPane().setBackground(BG);

        try {
            loadDataset(csv);
            calculateRisk(model, testData);
            buildDashboard(model, testData, tp, fp, tn, fn);
        } catch (Exception ex) {
            JOptionPane.showMessageDialog(this,
                    "Could not load analytics: " + ex.getMessage(),
                    "Analytics Error", JOptionPane.ERROR_MESSAGE);
            dispose();
        }
    }

    private void loadDataset(File csv) throws Exception {
        CSVLoader loader = new CSVLoader();
        loader.setSource(csv);
        allData = loader.getDataSet();
        if (allData.numAttributes() < 2) throw new Exception("Dataset must contain transaction fields and a class column.");
        classIndex = allData.numAttributes() - 1;
        allData.setClassIndex(classIndex);
        for (int c = 0; c < allData.numAttributes(); c++) {
            if (allData.attribute(c).name().equalsIgnoreCase("Amount")) amountIndex = c;
        }
        for (int i = 0; i < allData.numInstances(); i++) {
            Instance row = allData.instance(i);
            String label = classLabel(row, classIndex);
            if ("1".equals(label)) {
                fraudCount++;
                if (amountIndex >= 0 && !row.isMissing(amountIndex)) fraudAmount += row.value(amountIndex);
            } else if ("0".equals(label)) {
                genuineCount++;
                if (amountIndex >= 0 && !row.isMissing(amountIndex)) genuineAmount += row.value(amountIndex);
            }
        }
    }

    private String classLabel(Instance row, int index) {
        if (row.isMissing(index)) return "?";
        if (allData.classAttribute().isNominal()) return row.stringValue(index);
        return String.valueOf((int) row.value(index));
    }

    private void calculateRisk(RandomForest model, Instances testData) {
        if (model == null || testData == null || testData.classAttribute() == null || !testData.classAttribute().isNominal()) return;
        int fraudIndex = testData.classAttribute().indexOfValue("1");
        if (fraudIndex < 0) return;
        try {
            for (int i = 0; i < testData.numInstances(); i++) {
                Instance row = testData.instance(i);
                double[] probabilities = model.distributionForInstance(row);
                if (fraudIndex >= probabilities.length) continue;
                double risk = probabilities[fraudIndex];
                if (risk >= 0.30) {
                    String amount = "N/A";
                    if (amountIndex >= 0 && amountIndex < row.numAttributes() && !row.isMissing(amountIndex))
                        amount = MONEY.format(row.value(amountIndex));
                    String actual = row.classIsMissing() ? "Unknown" : row.stringValue(testData.classIndex());
                    highRiskRows.add(new RiskRow(i + 1, amount, risk * 100.0, actual));
                }
            }
            highRiskRows.sort(Comparator.comparingDouble((RiskRow r) -> r.risk).reversed());
            if (highRiskRows.size() > 15) highRiskRows.subList(15, highRiskRows.size()).clear();
        } catch (Exception ignored) {
            highRiskRows.clear();
        }
    }

    private void buildDashboard(RandomForest model, Instances testData, int tp, int fp, int tn, int fn) {
        int total = allData.numInstances();
        double accuracy = safePercent(tp + tn, tp + tn + fp + fn);
        double precision = safePercent(tp, tp + fp);
        double recall = safePercent(tp, tp + fn);
        double f1 = (precision + recall == 0) ? 0 : 2 * precision * recall / (precision + recall);
        double fraudRate = safePercent(fraudCount, total);

        JPanel page = new JPanel(new BorderLayout(14, 14));
        page.setBackground(BG);
        page.setBorder(new EmptyBorder(20, 22, 18, 22));

        JPanel heading = new JPanel();
        heading.setOpaque(false);
        heading.setLayout(new BoxLayout(heading, BoxLayout.Y_AXIS));
        JLabel title = label("CREDIT CARD FRAUD ANALYTICS", 25, TEXT, Font.BOLD);
        JLabel subtitle = label("Dataset intelligence  /  Random Forest model evaluation", 12, MUTED, Font.PLAIN);
        heading.add(title);
        heading.add(Box.createVerticalStrut(5));
        heading.add(subtitle);

        JPanel kpis = new JPanel(new GridLayout(2, 4, 12, 10));
        kpis.setOpaque(false);
        kpis.setPreferredSize(new Dimension(1100, 148));
        kpis.add(kpi("TOTAL TRANSACTIONS", String.format(Locale.US, "%,d", total), BLUE));
        kpis.add(kpi("FRAUD TRANSACTIONS", String.format(Locale.US, "%,d", fraudCount), RED));
        kpis.add(kpi("FRAUD AMOUNT", amountIndex < 0 ? "N/A" : MONEY.format(fraudAmount), CYAN));
        kpis.add(kpi("FRAUD RATE", String.format(Locale.US, "%.3f%%", fraudRate), GREEN));
        kpis.add(kpi("MODEL ACCURACY", String.format(Locale.US, "%.2f%%", accuracy), BLUE));
        kpis.add(kpi("PRECISION", String.format(Locale.US, "%.2f%%", precision), CYAN));
        kpis.add(kpi("RECALL", String.format(Locale.US, "%.2f%%", recall), ORANGE));
        kpis.add(kpi("F1 SCORE", String.format(Locale.US, "%.2f%%", f1), GREEN));

        JPanel charts = new JPanel(new GridLayout(2, 2, 12, 12));
        charts.setOpaque(false);
        charts.setPreferredSize(new Dimension(1100, 440));
        charts.add(new DonutPanel(fraudCount, genuineCount));
        charts.add(new AmountComparisonPanel());
        charts.add(new ConfusionPanel(tp, fp, tn, fn));
        charts.add(new HistogramPanel());

        JPanel riskSection = riskTablePanel(model, testData);
        riskSection.setPreferredSize(new Dimension(1100, 300));
        JPanel content = new JPanel();
        content.setOpaque(false);
        content.setLayout(new BoxLayout(content, BoxLayout.Y_AXIS));
        content.add(kpis);
        content.add(Box.createVerticalStrut(14));
        content.add(charts);
        content.add(Box.createVerticalStrut(14));
        content.add(riskSection);

        JScrollPane scroll = new JScrollPane(content);
        scroll.setBorder(null);
        scroll.getViewport().setBackground(BG);
        scroll.getVerticalScrollBar().setUnitIncrement(18);

        JPanel top = new JPanel(new BorderLayout());
        top.setOpaque(false);
        top.add(heading, BorderLayout.WEST);
        top.setBorder(new EmptyBorder(0, 0, 2, 0));

        JButton close = new JButton("Close Dashboard");
        close.setForeground(TEXT);
        close.setBackground(new Color(25, 49, 76));
        close.setFocusPainted(false);
        close.setBorder(BorderFactory.createCompoundBorder(BorderFactory.createLineBorder(BORDER), new EmptyBorder(8, 16, 8, 16)));
        close.addActionListener(e -> dispose());
        JLabel footnote = label("Analytics are calculated from the loaded CSV and the existing model evaluation.", 11, MUTED, Font.PLAIN);
        JPanel bottom = new JPanel(new BorderLayout());
        bottom.setOpaque(false);
        bottom.add(footnote, BorderLayout.WEST);
        bottom.add(close, BorderLayout.EAST);

        page.add(top, BorderLayout.NORTH);
        page.add(scroll, BorderLayout.CENTER);
        page.add(bottom, BorderLayout.SOUTH);
        setContentPane(page);
    }

    private double safePercent(double numerator, double denominator) {
        return denominator == 0 ? 0 : numerator * 100.0 / denominator;
    }

    private JLabel label(String text, int size, Color color, int style) {
        JLabel l = new JLabel(text);
        l.setForeground(color);
        l.setFont(new Font("Segoe UI", style, size));
        return l;
    }

    private JPanel kpi(String heading, String value, Color accent) {
        JPanel p = new JPanel(new BorderLayout(4, 8));
        p.setBackground(PANEL);
        p.setBorder(BorderFactory.createCompoundBorder(BorderFactory.createLineBorder(BORDER), new EmptyBorder(12, 14, 12, 14)));
        p.add(label(heading, 10, MUTED, Font.BOLD), BorderLayout.NORTH);
        p.add(label(value, 21, accent, Font.BOLD), BorderLayout.CENTER);
        return p;
    }

    private JPanel riskTablePanel(RandomForest model, Instances testData) {
        JPanel panel = basePanel("HIGHEST-RISK TEST TRANSACTIONS");
        if (model == null || testData == null) {
            panel.add(label("Train the model and run evaluation to view risk-ranked transactions.", 12, MUTED, Font.PLAIN), BorderLayout.CENTER);
            return panel;
        }
        if (highRiskRows.isEmpty()) {
            panel.add(label("No test transactions reached the medium-risk threshold (30%).", 12, MUTED, Font.PLAIN), BorderLayout.CENTER);
            return panel;
        }
        String[] columns = {"Test row", "Amount", "Fraud risk", "Actual class"};
        DefaultTableModel tableModel = new DefaultTableModel(columns, 0) {
            @Override public boolean isCellEditable(int row, int column) { return false; }
        };
        for (RiskRow r : highRiskRows)
            tableModel.addRow(new Object[]{r.row, r.amount, String.format(Locale.US, "%.2f%%", r.risk), r.actual});
        JTable table = new JTable(tableModel);
        table.setBackground(PANEL_ALT);
        table.setForeground(TEXT);
        table.setGridColor(BORDER);
        table.setRowHeight(27);
        table.setFont(new Font("Segoe UI", Font.PLAIN, 12));
        table.getTableHeader().setBackground(new Color(22, 46, 72));
        table.getTableHeader().setForeground(TEXT);
        table.getTableHeader().setFont(new Font("Segoe UI", Font.BOLD, 11));
        table.setFillsViewportHeight(true);
        JScrollPane tableScroll = new JScrollPane(table);
        tableScroll.setPreferredSize(new Dimension(600, 230));
        tableScroll.getViewport().setBackground(PANEL_ALT);
        tableScroll.setBorder(BorderFactory.createLineBorder(BORDER));
        panel.add(tableScroll, BorderLayout.CENTER);
        panel.add(label("Top 15 rows with predicted fraud probability of at least 30%. This is a risk score, not a confirmed fraud decision.", 11, MUTED, Font.PLAIN), BorderLayout.SOUTH);
        return panel;
    }

    private JPanel basePanel(String title) {
        JPanel p = new JPanel(new BorderLayout(8, 12));
        p.setBackground(PANEL);
        p.setBorder(BorderFactory.createCompoundBorder(BorderFactory.createLineBorder(BORDER), new EmptyBorder(13, 14, 13, 14)));
        p.add(label(title, 12, TEXT, Font.BOLD), BorderLayout.NORTH);
        return p;
    }

    private class DonutPanel extends JPanel {
        private final int fraud, genuine;
        DonutPanel(int fraud, int genuine) { this.fraud = fraud; this.genuine = genuine; setBackground(PANEL); setBorder(BorderFactory.createLineBorder(BORDER)); }
        @Override protected void paintComponent(Graphics g) {
            super.paintComponent(g); Graphics2D g2 = (Graphics2D) g.create();
            g2.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
            g2.setColor(TEXT); g2.setFont(new Font("Segoe UI", Font.BOLD, 12)); g2.drawString("FRAUD VS GENUINE", 15, 23);
            int total = fraud + genuine; int d = Math.min(172, Math.max(120, getHeight() - 74)); int x = (getWidth() - d) / 2; int y = 36 + Math.max(0, (getHeight() - 230) / 2);
            if (total > 0) {
                int genuineAngle = (int)Math.round(360.0 * genuine / total);
                g2.setColor(BLUE); g2.fillArc(x, y, d, d, 90, -genuineAngle);
                g2.setColor(RED); g2.fillArc(x, y, d, d, 90 - genuineAngle, -(360 - genuineAngle));
                int hole = (int)(d * .56); g2.setColor(PANEL); g2.fillOval(x + (d-hole)/2, y + (d-hole)/2, hole, hole);
                g2.setColor(TEXT); g2.setFont(new Font("Segoe UI", Font.BOLD, 16)); String pct = String.format(Locale.US, "%.2f%%", 100.0 * fraud / total); FontMetrics fm = g2.getFontMetrics(); g2.drawString(pct, x + (d-fm.stringWidth(pct))/2, y + d/2 + 6);
            }
            int ly = getHeight()-18; g2.setFont(new Font("Segoe UI", Font.PLAIN, 11)); g2.setColor(BLUE); g2.fillRect(16,ly-9,10,10); g2.setColor(TEXT); g2.drawString("Genuine: " + String.format(Locale.US,"%,d",genuine),31,ly);
            g2.setColor(RED); g2.fillRect(175,ly-9,10,10); g2.setColor(TEXT); g2.drawString("Fraud: " + String.format(Locale.US,"%,d",fraud),190,ly); g2.dispose();
        }
    }

    private class AmountComparisonPanel extends JPanel {
        AmountComparisonPanel() { setBackground(PANEL); setBorder(BorderFactory.createLineBorder(BORDER)); }
        @Override protected void paintComponent(Graphics g) {
            super.paintComponent(g); Graphics2D g2=(Graphics2D)g.create(); g2.setRenderingHint(RenderingHints.KEY_ANTIALIASING,RenderingHints.VALUE_ANTIALIAS_ON);
            g2.setColor(TEXT); g2.setFont(new Font("Segoe UI",Font.BOLD,12)); g2.drawString("TOTAL TRANSACTION AMOUNT BY CLASS",15,23);
            if (amountIndex < 0) { g2.setColor(MUTED); g2.drawString("No 'Amount' column found in this CSV dataset.",18,65); g2.dispose(); return; }
            double max=Math.max(1,Math.max(fraudAmount,genuineAmount)); int top=48, bottom=getHeight()-42, usable=bottom-top; int barW=Math.min(82,getWidth()/5);
            drawAmountBar(g2,getWidth()/3-barW/2,bottom,barW,usable,genuineAmount,max,BLUE,"Genuine");
            drawAmountBar(g2,2*getWidth()/3-barW/2,bottom,barW,usable,fraudAmount,max,RED,"Fraud");
            g2.dispose();
        }
        private void drawAmountBar(Graphics2D g2,int x,int bottom,int w,int usable,double value,double max,Color color,String name){
            int h=(int)(Math.max(0,usable-22)*value/max); g2.setColor(color); g2.fillRoundRect(x,bottom-h,w,Math.max(2,h),8,8);
            g2.setColor(TEXT); g2.setFont(new Font("Segoe UI",Font.BOLD,10)); String amount=MONEY.format(value); FontMetrics fm=g2.getFontMetrics(); g2.drawString(amount,x+(w-fm.stringWidth(amount))/2,Math.max(42,bottom-h-7));
            g2.setFont(new Font("Segoe UI",Font.PLAIN,10)); g2.drawString(name,x+(w-g2.getFontMetrics().stringWidth(name))/2,bottom+17);
        }
    }

    private class ConfusionPanel extends JPanel {
        private final int tp,fp,tn,fn;
        ConfusionPanel(int tp,int fp,int tn,int fn){this.tp=tp;this.fp=fp;this.tn=tn;this.fn=fn;setBackground(PANEL);setBorder(BorderFactory.createLineBorder(BORDER));}
        @Override protected void paintComponent(Graphics g){
            super.paintComponent(g);Graphics2D g2=(Graphics2D)g.create();g2.setRenderingHint(RenderingHints.KEY_ANTIALIASING,RenderingHints.VALUE_ANTIALIAS_ON);
            g2.setColor(TEXT);g2.setFont(new Font("Segoe UI",Font.BOLD,12));g2.drawString("RANDOM FOREST CONFUSION MATRIX",15,23);
            int[][] vals={{tn,fp},{fn,tp}};String[][] names={{"True Negative","False Positive"},{"False Negative","True Positive"}};Color[][] colors={{BLUE,ORANGE},{RED,GREEN}};
            int cellW=Math.min(190,(getWidth()-70)/2),cellH=55;int startX=(getWidth()-(cellW*2+10))/2,startY=48;
            for(int r=0;r<2;r++)for(int c=0;c<2;c++){int x=startX+c*(cellW+10),y=startY+r*(cellH+10);g2.setColor(new Color(colors[r][c].getRed(),colors[r][c].getGreen(),colors[r][c].getBlue(),38));g2.fillRoundRect(x,y,cellW,cellH,9,9);g2.setColor(colors[r][c]);g2.drawRoundRect(x,y,cellW,cellH,9,9);g2.setFont(new Font("Segoe UI",Font.BOLD,17));String v=String.format(Locale.US,"%,d",vals[r][c]);FontMetrics fm=g2.getFontMetrics();g2.drawString(v,x+(cellW-fm.stringWidth(v))/2,y+24);g2.setFont(new Font("Segoe UI",Font.PLAIN,10));fm=g2.getFontMetrics();g2.setColor(MUTED);g2.drawString(names[r][c],x+(cellW-fm.stringWidth(names[r][c]))/2,y+43);}
            g2.setColor(MUTED);g2.setFont(new Font("Segoe UI",Font.PLAIN,10));g2.drawString("Rows: actual class     Columns: predicted class",15,getHeight()-12);g2.dispose();
        }
    }

    private class HistogramPanel extends JPanel {
        private final int bins=8; private final int[][] counts=new int[2][bins]; private double min=0,max=1;
        HistogramPanel(){setBackground(PANEL);setBorder(BorderFactory.createLineBorder(BORDER));buildBins();}
        private void buildBins(){
            if(amountIndex<0)return;min=Double.POSITIVE_INFINITY;max=Double.NEGATIVE_INFINITY;
            for(int i=0;i<allData.numInstances();i++){Instance row=allData.instance(i);if(!row.isMissing(amountIndex)){min=Math.min(min,row.value(amountIndex));max=Math.max(max,row.value(amountIndex));}}
            if(!Double.isFinite(min)||!Double.isFinite(max)||max<=min){min=0;max=1;return;}
            for(int i=0;i<allData.numInstances();i++){Instance row=allData.instance(i);if(row.isMissing(amountIndex))continue;int cls="1".equals(classLabel(row,classIndex))?1:0;int b=(int)((row.value(amountIndex)-min)/(max-min)*bins);b=Math.max(0,Math.min(bins-1,b));counts[cls][b]++;}
        }
        @Override protected void paintComponent(Graphics g){
            super.paintComponent(g);Graphics2D g2=(Graphics2D)g.create();g2.setRenderingHint(RenderingHints.KEY_ANTIALIASING,RenderingHints.VALUE_ANTIALIAS_ON);g2.setColor(TEXT);g2.setFont(new Font("Segoe UI",Font.BOLD,12));g2.drawString("TRANSACTION AMOUNT DISTRIBUTION",15,23);
            if(amountIndex<0){g2.setColor(MUTED);g2.drawString("No 'Amount' column found in this dataset.",18,65);g2.dispose();return;}
            int left=30,top=48,bottom=getHeight()-36,plotH=bottom-top,plotW=getWidth()-55;int maxCount=1;for(int i=0;i<bins;i++)maxCount=Math.max(maxCount,counts[0][i]+counts[1][i]);
            int slot=Math.max(1,plotW/bins),barW=Math.max(5,(slot-8)/2);
            for(int i=0;i<bins;i++){int baseX=left+i*slot;int h1=(int)(plotH*.72*counts[0][i]/maxCount),h2=(int)(plotH*.72*counts[1][i]/maxCount);g2.setColor(BLUE);g2.fillRoundRect(baseX,bottom-h1,barW,Math.max(1,h1),4,4);g2.setColor(RED);g2.fillRoundRect(baseX+barW+3,bottom-h2,barW,Math.max(1,h2),4,4);}
            g2.setColor(MUTED);g2.setFont(new Font("Segoe UI",Font.PLAIN,9));g2.drawString("Lower amount",left,bottom+15);String high="Higher amount";g2.drawString(high,left+plotW-g2.getFontMetrics().stringWidth(high),bottom+15);
            g2.setColor(BLUE);g2.fillRect(getWidth()-145,18,9,9);g2.setColor(TEXT);g2.drawString("Genuine",getWidth()-132,27);g2.setColor(RED);g2.fillRect(getWidth()-75,18,9,9);g2.setColor(TEXT);g2.drawString("Fraud",getWidth()-62,27);g2.dispose();
        }
    }

    private static class RiskRow {
        final int row; final String amount; final double risk; final String actual;
        RiskRow(int row,String amount,double risk,String actual){this.row=row;this.amount=amount;this.risk=risk;this.actual=actual;}
    }
}

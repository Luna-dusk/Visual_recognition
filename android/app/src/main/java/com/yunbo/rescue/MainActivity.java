package com.yunbo.rescue;

import android.app.Activity;
import android.content.*;
import android.content.res.ColorStateList;
import android.content.res.Configuration;
import android.graphics.Bitmap;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.animation.ValueAnimator;
import android.os.*;
import android.util.Base64;
import android.view.*;
import android.widget.*;
import androidx.activity.OnBackPressedCallback;
import androidx.appcompat.app.AppCompatActivity;
import androidx.core.view.ViewCompat;
import androidx.core.view.WindowCompat;
import androidx.core.view.WindowInsetsCompat;
import com.google.android.material.badge.BadgeDrawable;
import com.google.android.material.button.MaterialButton;
import com.google.android.material.chip.Chip;
import com.google.android.material.chip.ChipGroup;
import com.google.android.material.navigation.NavigationBarView;
import com.google.android.material.bottomnavigation.BottomNavigationView;
import com.google.android.material.navigationrail.NavigationRailView;
import com.google.android.material.snackbar.Snackbar;
import com.google.android.material.switchmaterial.SwitchMaterial;
import com.google.android.material.textfield.TextInputEditText;
import com.google.android.material.textfield.TextInputLayout;
import org.json.*;
import java.io.ByteArrayOutputStream;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public final class MainActivity extends AppCompatActivity {
    private final Handler handler=new Handler(Looper.getMainLooper());
    private final MonitorState state=new MonitorState();
    private EventStore events;
    private android.content.SharedPreferences prefs;
    private HelmetConnection connection;
    private YoloConnection yoloConnection;
    private YoloResult yoloResult;
    private final EvidenceClock yoloClock=new EvidenceClock();
    private String yoloDetail="未配置 YOLO 服务";
    private boolean yoloTest;
    private int visionTab=2;
    private TextView yoloStatus,yoloMetrics,yoloPeople;
    private MaterialButton yoloToggle;
    private int generation, destination=R.id.nav_monitor;
    private boolean foreground, showRgb=true, alertsOnly;
    private LinearLayout root, content, alertBox, recentEvents, rgbPlaceholder, deviceActions;
    private ScrollView scroll;
    private NavigationBarView navigation;
    private TextView sourceText,heroTitle,heroDetail,heroMeta,radarText,rgbText,thermalText,thermalRange,postureText,actionText,feedText,rgbHint;
    private TextView radarMini,thermalMini,rgbMini,visionText;
    private ThermalView thermal;
    private ImageView rgb;
    private TextInputEditText wsInput,rgbInput,thermalInput,yoloInput,aiInput;
    private Bitmap lastRgb;
    private int bg,surface,ink,muted,primary,line,soft,warn,error;
    private long lastMalformed;
    private LinearLayout chatMessages,chatComposer,chatAttachment;
    private EditText chatInput;
    private MaterialButton chatSend,chatAttach;
    private ImageView chatThumb;
    private View chatThinking,chatEmptyPanel;
    private Bitmap chatShot;
    private String chatShotData;
    private boolean chatBusy;
    private final List<ChatTurn> chatHistory=new ArrayList<>();
    private final ExecutorService chatExecutor=Executors.newFixedThreadPool(2);
    private static final int CHAT_HISTORY_LIMIT=24;
    private final Runnable tick=new Runnable(){@Override public void run(){
        if(!foreground)return;
        if(state.demo) {
            long now=SystemClock.elapsedRealtime();
            state.radarClock.accept(now,0);state.thermalClock.accept(now,0);state.visionClock.accept(now,0);
        }
        refresh();handler.postDelayed(this,1000);
    }};

    @Override protected void onCreate(Bundle saved) {
        getDelegate().setLocalNightMode(androidx.appcompat.app.AppCompatDelegate.MODE_NIGHT_NO);
        super.onCreate(saved);
        prefs=getSharedPreferences("helmet",MODE_PRIVATE); events=new EventStore(this);loadChatHistory();
        state.demo=prefs.getBoolean("demo",true);
        if(state.demo)state.makeDemo(); else {
            state.clearCurrent();state.connection="尚未连接";
            state.alarm=prefs.getBoolean("live_alarm",false);state.acknowledged=prefs.getBoolean("live_ack",false);
            state.alarmTest=prefs.getBoolean("live_alarm_test",false);
        }
        if(saved!=null){destination=saved.getInt("destination",R.id.nav_monitor);showRgb=saved.getBoolean("rgb");visionTab=saved.getInt("visionTab",2);}
        configureColors();buildShell();showPage();if(saved==null)root.post(this::animatePage);
        getOnBackPressedDispatcher().addCallback(this,new OnBackPressedCallback(true){
            @Override public void handleOnBackPressed(){
                if(destination!=R.id.nav_monitor)navigation.setSelectedItemId(R.id.nav_monitor);
                else {setEnabled(false);getOnBackPressedDispatcher().onBackPressed();setEnabled(true);}
            }
        });
    }
    @Override protected void onSaveInstanceState(Bundle out){
        out.putInt("destination",destination);out.putBoolean("rgb",showRgb);out.putInt("visionTab",visionTab);super.onSaveInstanceState(out);
    }
    @Override protected void onStart(){
        super.onStart();foreground=true;
        if(!state.demo){if(prefs.getBoolean("monitoring",true))connect();else state.connection="已手动断开";}
        handler.post(tick);
    }
    @Override protected void onStop(){
        foreground=false;handler.removeCallbacks(tick);stopConnection();
        if(!state.demo){persistAlarm();state.connected=false;state.connection="监测已暂停 · 返回后重新连接";}
        super.onStop();
    }
    @Override protected void onDestroy(){chatExecutor.shutdownNow();super.onDestroy();}
    private void configureColors(){
        bg=0xffEFF2F3;surface=0xffFFFFFF;ink=0xff202D32;muted=0xff5C6B71;
        primary=0xff086C61;line=0xffDDE4E6;soft=0xffE5F0ED;warn=0xff8C5417;error=0xffB5363B;
        neutralChipBg=0xffE9EDEF;picDark=0xff1E2A31;picMuted=0xff93A6AE;
    }
    private int neutralChipBg,picDark,picMuted;
    private void buildShell(){
        WindowCompat.setDecorFitsSystemWindows(getWindow(),false);
        root=vertical();root.setBackgroundColor(bg);setContentView(root);
        WindowCompat.getInsetsController(getWindow(),root).setAppearanceLightNavigationBars(true);
        WindowCompat.getInsetsController(getWindow(),root).setAppearanceLightStatusBars(true);
        ViewCompat.setOnApplyWindowInsetsListener(root,(v,insets)->{
            var bars=insets.getInsets(WindowInsetsCompat.Type.systemBars()|WindowInsetsCompat.Type.displayCutout()|WindowInsetsCompat.Type.ime());
            v.setPadding(bars.left,bars.top,bars.right,bars.bottom);return WindowInsetsCompat.CONSUMED;
        });
        LinearLayout header=horizontal();header.setGravity(Gravity.CENTER_VERTICAL);header.setPadding(dp(16),dp(2),dp(8),dp(2));header.setMinimumHeight(dp(56));header.setBackgroundColor(surface);
        ImageView mark=new ImageView(this);mark.setImageResource(R.drawable.ic_launcher);mark.setContentDescription("云波安视");
        header.addView(mark,new LinearLayout.LayoutParams(dp(28),dp(28)));
        LinearLayout title=vertical();title.setPadding(dp(10),0,0,0);
        title.addView(text("云波安视",18,ink,true));
        header.addView(title,new LinearLayout.LayoutParams(0,-2,1));root.addView(header);
        View divider=new View(this);divider.setBackgroundColor(line);root.addView(divider,new LinearLayout.LayoutParams(-1,dp(1)));
        alertBox=vertical();alertBox.setPadding(dp(16),0,dp(16),0);root.addView(alertBox);
        LinearLayout area=horizontal();root.addView(area,new LinearLayout.LayoutParams(-1,0,1));
        boolean wide=getResources().getConfiguration().screenWidthDp>=600;
        if(wide){
            NavigationRailView rail=new NavigationRailView(this);
            if(getResources().getConfiguration().screenHeightDp<500){rail.setItemMinimumHeight(dp(48));rail.setItemPaddingTop(dp(2));rail.setItemPaddingBottom(dp(2));rail.setPadding(0,0,0,0);rail.setMenuGravity(Gravity.TOP);}
            navigation=rail;area.addView(navigation,new LinearLayout.LayoutParams(dp(88),-1));
        }
        else navigation=new BottomNavigationView(this);
        navigation.inflateMenu(R.menu.navigation);navigation.setLabelVisibilityMode(NavigationBarView.LABEL_VISIBILITY_LABELED);
        navigation.setItemActiveIndicatorColor(ColorStateList.valueOf(neutralChipBg));
        navigation.setItemIconSize(dp(22));navigation.setItemPaddingTop(dp(6));navigation.setItemPaddingBottom(dp(6));
        if(wide&&getResources().getConfiguration().screenHeightDp<500){navigation.setItemPaddingTop(0);navigation.setItemPaddingBottom(0);}
        navigation.setItemIconTintList(new ColorStateList(new int[][]{new int[]{android.R.attr.state_checked},new int[]{}},new int[]{ink,muted}));
        navigation.setItemTextColor(navigation.getItemIconTintList());navigation.setBackgroundColor(surface);
        scroll=new ScrollView(this);scroll.setFillViewport(true);scroll.setClipToPadding(false);
        scroll.setVerticalFadingEdgeEnabled(true);scroll.setFadingEdgeLength(dp(28));
        LinearLayout workspace=vertical();area.addView(workspace,new LinearLayout.LayoutParams(0,-1,1));
        workspace.addView(scroll,new LinearLayout.LayoutParams(-1,0,1));
        content=vertical();content.setPadding(dp(wide?32:16),dp(8),dp(wide?32:16),dp(24));scroll.addView(content);
        deviceActions=horizontal();deviceActions.setPadding(dp(16),dp(8),dp(16),dp(8));deviceActions.setBackgroundColor(surface);
        MaterialButton save=button("保存并连接",true);save.setIconResource(R.drawable.ic_link);save.setOnClickListener(v->saveAndConnect());
        deviceActions.addView(save,new LinearLayout.LayoutParams(-1,dp(48)));workspace.addView(deviceActions);
        chatComposer=vertical();chatComposer.setPadding(dp(16),dp(6),dp(16),dp(8));chatComposer.setBackgroundColor(surface);chatComposer.setVisibility(View.GONE);
        View composerLine=new View(this);composerLine.setBackgroundColor(line);chatComposer.addView(composerLine,new LinearLayout.LayoutParams(-1,dp(1)));
        chatAttachment=horizontal();chatAttachment.setGravity(Gravity.CENTER_VERTICAL);chatAttachment.setVisibility(View.GONE);
        chatThumb=new ImageView(this);chatThumb.setScaleType(ImageView.ScaleType.CENTER_CROP);chatThumb.setBackground(round(picDark,8));chatThumb.setClipToOutline(true);chatThumb.setContentDescription("待发送的现场截图");
        chatAttachment.addView(chatThumb,new LinearLayout.LayoutParams(dp(48),dp(36)));
        TextView attached=text("已添加现场截图",12,muted,false);attached.setPadding(dp(8),0,dp(4),0);chatAttachment.addView(attached,new LinearLayout.LayoutParams(0,-2,1));
        MaterialButton removeShot=button("移除",false);removeShot.setTextSize(12);removeShot.setMinWidth(0);removeShot.setMinimumWidth(0);removeShot.setPadding(dp(8),0,dp(8),0);removeShot.setOnClickListener(v->clearChatShot());chatAttachment.addView(removeShot);
        chatComposer.addView(chatAttachment);
        LinearLayout composer=horizontal();composer.setGravity(Gravity.BOTTOM);
        chatInput=new EditText(this);chatInput.setHint("输入消息，点右侧发送");chatInput.setTextSize(14);chatInput.setTextColor(ink);chatInput.setHintTextColor(muted);
        chatInput.setInputType(android.text.InputType.TYPE_CLASS_TEXT|android.text.InputType.TYPE_TEXT_FLAG_MULTI_LINE|android.text.InputType.TYPE_TEXT_FLAG_CAP_SENTENCES);
        chatInput.setSingleLine(false);chatInput.setMaxLines(4);chatInput.setMinHeight(dp(48));chatInput.setPadding(dp(12),dp(10),dp(12),dp(10));chatInput.setBackground(outline(surface,12,line));
        chatInput.setOnFocusChangeListener((v,focused)->chatInput.setBackground(outline(surface,12,focused?ink:line)));
        composer.addView(chatInput,new LinearLayout.LayoutParams(0,-2,1));
        View inputGap=new View(this);composer.addView(inputGap,new LinearLayout.LayoutParams(dp(8),1));
        chatAttach=new MaterialButton(this,null,com.google.android.material.R.attr.borderlessButtonStyle);
        chatAttach.setText("添加截图");chatAttach.setTextSize(13);chatAttach.setAllCaps(false);chatAttach.setTextColor(ink);
        chatAttach.setIconResource(R.drawable.ic_camera);chatAttach.setIconTint(ColorStateList.valueOf(ink));chatAttach.setIconPadding(dp(4));chatAttach.setIconGravity(MaterialButton.ICON_GRAVITY_TEXT_START);
        chatAttach.setContentDescription("添加现场截图");chatAttach.setMinimumWidth(dp(48));chatAttach.setMinimumHeight(dp(48));chatAttach.setMinHeight(dp(48));chatAttach.setInsetTop(0);chatAttach.setInsetBottom(0);chatAttach.setPadding(dp(8),0,dp(8),0);
        chatAttach.setOnClickListener(v->attachChatShot());
        composer.addView(chatAttach,new LinearLayout.LayoutParams(-2,dp(48)));
        chatSend=button("发送",true);chatSend.setIconResource(R.drawable.ic_send);chatSend.setTextSize(14);chatSend.setContentDescription("发送消息");chatSend.setOnClickListener(v->sendChat());
        composer.addView(chatSend,new LinearLayout.LayoutParams(-2,dp(48)));
        chatComposer.addView(composer);
        workspace.addView(chatComposer,new LinearLayout.LayoutParams(-1,-2));
        if(!wide){View navDivider=new View(this);navDivider.setBackgroundColor(line);root.addView(navDivider,new LinearLayout.LayoutParams(-1,dp(1)));root.addView(navigation,new LinearLayout.LayoutParams(-1,-2));}
        navigation.setSelectedItemId(destination);
        navigation.setOnItemSelectedListener(item->{boolean changed=destination!=item.getItemId();destination=item.getItemId();showPage();scroll.scrollTo(0,0);if(changed)animatePage();return true;});
        if(prefs.getBoolean("awake",true))getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
    }
    private void showPage(){
        deviceActions.setVisibility(destination==R.id.nav_devices?View.VISIBLE:View.GONE);
        if(chatComposer!=null)chatComposer.setVisibility(destination==R.id.nav_assistant?View.VISIBLE:View.GONE);
        content.removeAllViews();thermal=null;rgb=null;sourceText=null;heroTitle=null;heroDetail=null;heroMeta=null;
        radarText=null;rgbText=null;thermalText=null;thermalRange=null;postureText=null;actionText=null;feedText=null;
        wsInput=null;rgbInput=null;thermalInput=null;yoloInput=null;aiInput=null;yoloStatus=null;yoloMetrics=null;yoloPeople=null;yoloToggle=null;
        recentEvents=null;rgbPlaceholder=null;rgbHint=null;
        radarMini=null;thermalMini=null;rgbMini=null;visionText=null;
        chatMessages=null;chatThinking=null;chatEmptyPanel=null;
        alarmRendered=false;
        LinearLayout source=horizontal();source.setGravity(Gravity.CENTER_VERTICAL);source.setMinimumHeight(dp(32));
        sourceText=text("",12,primary,false);source.addView(sourceText,new LinearLayout.LayoutParams(0,-2,1));
        content.addView(source);gap(content,4);
        if(destination==R.id.nav_monitor)monitorPage();
        else if(destination==R.id.nav_vision)visionPage();
        else if(destination==R.id.nav_assistant)assistantPage();
        else if(destination==R.id.nav_records)recordsPage();
        else devicesPage();
        refresh();
    }
    private void monitorPage(){
        LinearLayout page=content,secondary=null;
        boolean expanded=getResources().getConfiguration().screenWidthDp>=840;
        if(expanded){
            LinearLayout columns=horizontal();columns.setBaselineAligned(false);
            LinearLayout main=vertical();secondary=vertical();
            columns.addView(main,new LinearLayout.LayoutParams(0,-2,.56f));
            LinearLayout.LayoutParams side=new LinearLayout.LayoutParams(0,-2,.44f);side.setMarginStart(dp(24));
            columns.addView(secondary,side);page.addView(columns);content=main;
        }
        LinearLayout viewHeading=horizontal();viewHeading.setGravity(Gravity.CENTER_VERTICAL);
        viewHeading.addView(text("现场画面",18,ink,true),new LinearLayout.LayoutParams(0,-2,1));
        for(int i=0;i<2;i++){
            final boolean color=i==0;TextView tab=text(color?"RGB":"热像",14,showRgb==color?ink:muted,showRgb==color);
            touchFeedback(tab);tab.setGravity(Gravity.CENTER);tab.setMinWidth(dp(60));tab.setMinHeight(dp(48));
            if(showRgb==color)tab.setBackground(round(neutralChipBg,10));
            tab.setContentDescription((color?"RGB 画面":"热成像")+(showRgb==color?"，已选择":""));
            tab.setOnClickListener(v->{showRgb=color;showPage();animatePage();});viewHeading.addView(tab);
        }
        content.addView(viewHeading);gap(content,8);
        int height=expanded?280:Math.min(state.alarm?220:260,Math.round((getResources().getConfiguration().screenWidthDp-32)*.75f));
        if(showRgb)addRgb(height);else addThermal(height);
        gap(content,12);
        LinearLayout channels=horizontal();channels.setBaselineAligned(false);channels.setBackground(round(surface,12));
        radarMini=miniChannel(channels,R.drawable.ic_radar,"雷达");thermalMini=miniChannel(channels,R.drawable.ic_thermal,"最高温");rgbMini=miniChannel(channels,R.drawable.ic_vision,"YOLO");
        content.addView(channels);gap(content,16);
        LinearLayout judgment=vertical();judgment.setPadding(0,0,0,dp(4));
        heroTitle=text("",18,ink,true);heroDetail=text("",13,muted,false);heroMeta=text("",12,muted,false);
        judgment.addView(heroTitle);gap(judgment,4);judgment.addView(heroDetail);gap(judgment,4);judgment.addView(heroMeta);content.addView(judgment);
        if(expanded)content=secondary;else gap(content,16);
        section("通道详情","连接设置",()->navigation.setSelectedItemId(R.id.nav_devices));
        LinearLayout evidence=panel();
        radarText=evidenceRow(evidence,R.drawable.ic_radar,"毫米波雷达","IWR1843BOOST");divider(evidence);
        thermalText=evidenceRow(evidence,R.drawable.ic_thermal,"热成像","32×24");divider(evidence);
        visionText=evidenceRow(evidence,R.drawable.ic_vision,"YOLO 识别","电脑推理");content.addView(evidence);
        gap(content,20);section("最近动态","全部记录",()->navigation.setSelectedItemId(R.id.nav_records));
        recentEvents=vertical();content.addView(recentEvents);renderRecent();
        gap(content,16);content.addView(text("辅助结果需现场核验，暂未发现线索不代表区域无人。",12,muted,false));
        content=page;
    }
    private void visionPage(){
        LinearLayout tabs=horizontal();tabs.setPadding(dp(3),dp(3),dp(3),dp(3));tabs.setBackground(round(0xffE9EDEF,12));
        String[] names={"热成像","RGB 画面","YOLO 识别"};
        for(int i=0;i<3;i++){
            final int selected=i;TextView tab=text(names[i],14,visionTab==i?ink:muted,visionTab==i);
            touchFeedback(tab);tab.setGravity(Gravity.CENTER);tab.setMinHeight(dp(48));
            if(visionTab==i)tab.setBackground(round(surface,9));
            tab.setContentDescription(names[i]+(visionTab==i?"，已选择":""));
            tab.setOnClickListener(v->{visionTab=selected;showPage();animatePage();});
            tabs.addView(tab,new LinearLayout.LayoutParams(0,-2,1));
        }
        content.addView(tabs);gap(content,16);
        if(visionTab==0){
            addThermal(state.alarm?200:240);gap(content,12);
            content.addView(text("32 × 24 温度矩阵 · 色带随当前帧范围变化",12,muted,false));
        }else{
            addRgb(state.alarm?200:240);gap(content,16);
            if(visionTab==2){
                addYoloSummary();gap(content,12);
                content.addView(text("姿态与动作独立输出，单帧卧姿不代表跌倒。",12,muted,false));
            }
        }
        gap(content,12);MaterialButton setup=button(visionTab==2?"配置 YOLO 与画面地址":"画面连接设置",false);
        setup.setIconResource(R.drawable.ic_link);setup.setOnClickListener(v->navigation.setSelectedItemId(R.id.nav_devices));content.addView(setup);
    }
    private void assistantPage(){
        LinearLayout head=horizontal();head.setGravity(Gravity.CENTER_VERTICAL);
        head.addView(text("现场助手",22,ink,true),new LinearLayout.LayoutParams(0,-2,1));
        MaterialButton clear=button("清空",false);clear.setTextSize(12);clear.setOnClickListener(v->{
            chatHistory.clear();saveChatHistory();clearChatShot();if(chatInput!=null)chatInput.setText("");showPage();
        });head.addView(clear);content.addView(head);gap(content,4);
        content.addView(text("结合当前设备状态与画面进行对话，回复仅供参考。",13,muted,false));gap(content,8);
        LinearLayout notice=panel();notice.addView(text("对话内容会发送到 DeepSeek 云端，请勿输入无关的敏感信息。AI 回复不能替代现场安全判断。",13,muted,false));content.addView(notice);gap(content,12);
        if(chatServiceBase()==null){
            LinearLayout setup=panel();setup.addView(text("尚未配置 AI 对话服务",18,ink,true));gap(setup,6);
            setup.addView(text("请先在设备页填写电脑工作台地址（可与 YOLO 服务地址相同），并确保电脑端已填写 DeepSeek API Key。",14,muted,false));gap(setup,12);
            MaterialButton go=button("去设备页配置",true);go.setIconResource(R.drawable.ic_link);go.setOnClickListener(v->navigation.setSelectedItemId(R.id.nav_devices));setup.addView(go);
            content.addView(setup);gap(content,12);
        }
        chatMessages=vertical();content.addView(chatMessages);
        if(chatHistory.isEmpty())renderChatEmpty();else renderChatHistory();
        gap(content,12);content.addView(text("输入框在页面底部；可先点相机按钮添加当前 RGB 画面再提问。",12,muted,false));
    }
    private void renderChatEmpty(){
        if(chatMessages==null)return;
        LinearLayout empty=panel();
        empty.addView(icon(R.drawable.ic_assistant,muted),new LinearLayout.LayoutParams(dp(32),dp(32)));gap(empty,12);
        empty.addView(text("可以这样问",18,ink,true));gap(empty,6);
        empty.addView(text("“现在现场是什么情况？”\n“雷达和 YOLO 的结果怎么理解？”\n“画面里有哪些需要注意的地方？”",14,muted,false));gap(empty,12);
        MaterialButton shot=button("添加现场截图并提问",false);shot.setIconResource(R.drawable.ic_camera);shot.setOnClickListener(v->attachChatShot());empty.addView(shot);
        chatEmptyPanel=empty;chatMessages.addView(empty);
    }
    private void renderChatHistory(){
        if(chatMessages==null)return;
        chatMessages.removeAllViews();chatEmptyPanel=null;
        for(ChatTurn turn:chatHistory)addChatBubble(turn.role,turn.text,null);
        scrollChatToBottom();
    }
    private View addChatBubble(String role,String message,Bitmap image){
        if(chatMessages==null)return null;
        if(chatEmptyPanel!=null){chatMessages.removeView(chatEmptyPanel);chatEmptyPanel=null;}
        boolean user="user".equals(role),isError="error".equals(role);
        LinearLayout row=horizontal();row.setGravity(user?Gravity.END:Gravity.START);
        LinearLayout bubble=vertical();bubble.setPadding(dp(12),dp(10),dp(12),dp(10));
        bubble.setBackground(user?round(ink,12):isError?outline(0xffFCEBED,12,0xffF2C9CD):outline(surface,12,line));
        TextView body=text(message,14,user?0xffffffff:isError?error:ink,false);
        body.setTextIsSelectable(true);body.setMaxWidth(dp(290));bubble.addView(body);
        if(image!=null){
            gap(bubble,8);ImageView shot=new ImageView(this);shot.setScaleType(ImageView.ScaleType.FIT_CENTER);
            shot.setBackground(round(picDark,8));shot.setClipToOutline(true);shot.setImageBitmap(image);shot.setContentDescription("消息中的现场截图");
            bubble.addView(shot,new LinearLayout.LayoutParams(dp(200),dp(150)));
        }
        row.addView(bubble,new LinearLayout.LayoutParams(-2,-2));
        LinearLayout.LayoutParams lp=new LinearLayout.LayoutParams(-1,-2);lp.bottomMargin=dp(8);chatMessages.addView(row,lp);
        scrollChatToBottom();return row;
    }
    private void scrollChatToBottom(){
        if(chatMessages==null)return;
        chatMessages.post(()->{if(scroll!=null)scroll.fullScroll(View.FOCUS_DOWN);});
    }
    private void attachChatShot(){
        Bitmap source=lastRgb;
        if(source==null){snack("当前没有可用的现场画面，请先连接并等待 RGB 画面");return;}
        chatExecutor.execute(()->{
            try{
                Bitmap scaled=scaleForChat(source);
                ByteArrayOutputStream out=new ByteArrayOutputStream();
                scaled.compress(Bitmap.CompressFormat.JPEG,82,out);
                String data="data:image/jpeg;base64,"+Base64.encodeToString(out.toByteArray(),Base64.NO_WRAP);
                handler.post(()->{
                    chatShot=scaled;chatShotData=data;
                    if(chatThumb!=null)chatThumb.setImageBitmap(scaled);
                    if(chatAttachment!=null)chatAttachment.setVisibility(View.VISIBLE);
                    if(chatInput!=null)chatInput.requestFocus();
                    snack("已添加当前现场截图");
                });
            }catch(Exception e){handler.post(()->snack("截图处理失败，请重试"));}
        });
    }
    private Bitmap scaleForChat(Bitmap source){
        int max=1024,w=source.getWidth(),h=source.getHeight();
        float scale=Math.min(1f,(float)max/Math.max(w,h));
        if(scale>=1f)return source;
        return Bitmap.createScaledBitmap(source,Math.max(1,Math.round(w*scale)),Math.max(1,Math.round(h*scale)),true);
    }
    private void clearChatShot(){
        chatShot=null;chatShotData=null;
        if(chatThumb!=null)chatThumb.setImageDrawable(null);
        if(chatAttachment!=null)chatAttachment.setVisibility(View.GONE);
    }
    private void sendChat(){
        if(chatBusy||chatInput==null)return;
        String text=chatInput.getText().toString().trim();
        if(text.isEmpty()&&chatShotData==null){snack("请输入消息或添加现场截图");return;}
        String base=chatServiceBase();
        if(base==null){
            snack("请先在设备页填写 AI 对话服务地址（或 YOLO 服务地址）");
            navigation.setSelectedItemId(R.id.nav_devices);return;
        }
        String message=text.isEmpty()?"请描述这张现场截图，并指出值得注意的情况。":text;
        if(message.length()>6000)message=message.substring(0,6000);
        String image=chatShotData;Bitmap shot=chatShot;
        chatInput.setText("");clearChatShot();
        chatHistory.add(new ChatTurn("user",message));trimChatHistory();
        addChatBubble("user",message,shot);saveChatHistory();
        setChatBusy(true);chatThinking=addChatBubble("assistant","正在思考…",null);
        try{
            JSONArray messages=new JSONArray();
            int start=Math.max(0,chatHistory.size()-CHAT_HISTORY_LIMIT);
            for(int i=start;i<chatHistory.size();i++){
                ChatTurn turn=chatHistory.get(i);JSONObject item=new JSONObject();
                item.put("role",turn.role);item.put("content",turn.text);messages.put(item);
            }
            JSONObject request=new JSONObject();request.put("messages",messages);request.put("context",aiContext());
            if(image!=null)request.put("image",image);
            String body=request.toString();
            chatExecutor.execute(()->{
                try{
                    String reply=requestChat(base+"/ai/chat",body);
                    handler.post(()->{
                        if(chatThinking!=null&&chatMessages!=null){chatMessages.removeView(chatThinking);chatThinking=null;}
                        chatHistory.add(new ChatTurn("assistant",reply));trimChatHistory();saveChatHistory();
                        addChatBubble("assistant",reply,null);setChatBusy(false);
                    });
                }catch(Exception e){
                    handler.post(()->{
                        if(chatThinking!=null&&chatMessages!=null){chatMessages.removeView(chatThinking);chatThinking=null;}
                        addChatBubble("error","发送失败："+(e.getMessage()==null?"请检查电脑端 AI 服务":e.getMessage()),null);
                        setChatBusy(false);
                    });
                }
            });
        }catch(Exception e){
            if(chatThinking!=null&&chatMessages!=null){chatMessages.removeView(chatThinking);chatThinking=null;}
            addChatBubble("error","无法生成请求："+e.getMessage(),null);setChatBusy(false);
        }
    }
    private void setChatBusy(boolean busy){
        chatBusy=busy;
        if(chatSend!=null)chatSend.setEnabled(!busy);
        if(chatAttach!=null)chatAttach.setEnabled(!busy);
    }
    private String chatServiceBase(){
        String value=prefs.getString("ai","");
        if(value.isEmpty())value=prefs.getString("yolo","");
        if(value.isEmpty())return null;
        try{return YoloConnection.baseUrl(value);}catch(Exception e){return null;}
    }
    private String aiContext(){
        long now=SystemClock.elapsedRealtime();
        StringBuilder text=new StringBuilder();
        text.append("数据来源：").append(state.demo?"演示数据":state.testSource?"测试网关":"设备数据").append('\n');
        text.append("连接状态：").append(state.connection).append('\n');
        boolean radarFresh=state.radarClock.fresh(now)&&!state.paused;
        text.append("雷达：").append(state.demo?(state.alarm?"演示告警":"演示活动线索"):radarFresh?MonitorState.label(state.status)+"，"+age(state.radarClock,now):"无有效数据").append('\n');
        boolean thermalFresh=state.thermalClock.fresh(now)&&state.temperatures!=null;
        if(thermalFresh){
            float low=Float.MAX_VALUE,high=-Float.MAX_VALUE;
            for(float value:state.temperatures){low=Math.min(low,value);high=Math.max(high,value);}
            text.append(String.format(Locale.CHINA,"热成像：32×24，范围 %.1f–%.1f°C，%s%n",low,high,age(state.thermalClock,now)));
        }else text.append("热成像：无有效数据\n");
        boolean yoloFresh=yoloResult!=null&&yoloResult.valid&&yoloClock.age(now)<=1500;
        text.append("YOLO：").append(yoloFresh?yoloResult.people+" 人，姿态 "+yoloResult.posture+"，动作 "+yoloResult.action+"，"+age(yoloClock,now):"无有效数据").append('\n');
        text.append("告警：").append(state.alarm?(state.acknowledged?"已阅，等待电脑端解除":"待处理"):"无").append('\n');
        return text.toString();
    }
    private String requestChat(String address,String body) throws Exception{
        HttpURLConnection c=(HttpURLConnection)new URL(address).openConnection();
        try{
            c.setConnectTimeout(8000);c.setReadTimeout(100000);c.setUseCaches(false);
            c.setInstanceFollowRedirects(false);c.setRequestMethod("POST");c.setDoOutput(true);
            c.setRequestProperty("Content-Type","application/json; charset=utf-8");
            c.setRequestProperty("Accept","application/json");
            byte[] payload=body.getBytes(StandardCharsets.UTF_8);
            c.setFixedLengthStreamingMode(payload.length);
            try(OutputStream out=c.getOutputStream()){out.write(payload);}
            int code=c.getResponseCode();
            InputStream stream=code==200?c.getInputStream():c.getErrorStream();
            if(stream==null)throw new Exception("AI 服务 HTTP "+code);
            ByteArrayOutputStream buffer=new ByteArrayOutputStream();
            try(InputStream in=stream){
                byte[] chunk=new byte[4096];int n;
                while((n=in.read(chunk))>=0){
                    if(buffer.size()+n>1_000_000)throw new Exception("AI 返回数据过大");
                    buffer.write(chunk,0,n);
                }
            }
            JSONObject data;
            try{data=new JSONObject(buffer.toString(StandardCharsets.UTF_8.name()));}
            catch(Exception e){throw new Exception(code==200?"AI 返回格式无效":"AI 服务 HTTP "+code);}
            if(code!=200)throw new Exception(data.optString("message","AI 服务 HTTP "+code));
            String reply=data.optString("reply","").trim();
            if(reply.isEmpty())throw new Exception("AI 没有返回内容");
            return reply;
        }finally{c.disconnect();}
    }
    private void loadChatHistory(){
        chatHistory.clear();
        try{
            JSONArray saved=new JSONArray(prefs.getString("chat_history","[]"));
            for(int i=0;i<saved.length();i++){
                JSONObject item=saved.optJSONObject(i);if(item==null)continue;
                String role=item.optString("role"),value=item.optString("text");
                if((role.equals("user")||role.equals("assistant"))&&!value.isEmpty())chatHistory.add(new ChatTurn(role,value));
            }
        }catch(Exception ignored){}
        trimChatHistory();
    }
    private void saveChatHistory(){
        JSONArray saved=new JSONArray();
        for(ChatTurn turn:chatHistory){
            try{JSONObject item=new JSONObject();item.put("role",turn.role);item.put("text",turn.text);saved.put(item);}catch(Exception ignored){}
        }
        prefs.edit().putString("chat_history",saved.toString()).apply();
    }
    private void trimChatHistory(){while(chatHistory.size()>CHAT_HISTORY_LIMIT)chatHistory.remove(0);}
    private static final class ChatTurn{
        final String role,text;
        ChatTurn(String role,String text){this.role=role;this.text=text;}
    }
    private void addRgb(int height){
        LinearLayout media=vertical();
        rgb=new ImageView(this);rgb.setScaleType(ImageView.ScaleType.FIT_CENTER);rgb.setContentDescription("RGB 相机画面");
        FrameLayout picture=new FrameLayout(this);picture.setBackground(round(picDark,12));picture.setClipToOutline(true);
        picture.addView(rgb,new FrameLayout.LayoutParams(-1,-1));
        rgbPlaceholder=vertical();rgbPlaceholder.setGravity(Gravity.CENTER);rgbPlaceholder.setPadding(dp(20),dp(12),dp(20),dp(12));
        rgbPlaceholder.addView(icon(R.drawable.ic_camera,picMuted),new LinearLayout.LayoutParams(dp(36),dp(36)));gap(rgbPlaceholder,12);
        TextView waiting=text("等待现场画面",16,0xffEAF0F2,true);waiting.setGravity(Gravity.CENTER);rgbPlaceholder.addView(waiting);gap(rgbPlaceholder,4);
        rgbHint=text("请检查摄像头或共享画面服务",13,picMuted,false);rgbHint.setGravity(Gravity.CENTER);rgbPlaceholder.addView(rgbHint);
        picture.addView(rgbPlaceholder,new FrameLayout.LayoutParams(-1,-1));
        media.addView(picture,new LinearLayout.LayoutParams(-1,dp(previewHeight(height))));
        feedText=text("",12,muted,false);gap(media,8);media.addView(feedText);content.addView(media);
    }
    private void addYoloSummary(){
        LinearLayout service=panel();LinearLayout row=horizontal();row.setGravity(Gravity.CENTER_VERTICAL);
        row.addView(icon(R.drawable.ic_vision,muted),new LinearLayout.LayoutParams(dp(22),dp(22)));
        LinearLayout words=vertical();words.setPadding(dp(10),0,dp(6),0);words.addView(text("YOLO 识别",16,ink,true));
        yoloStatus=text("",12,muted,false);gap(words,4);words.addView(yoloStatus);row.addView(words,new LinearLayout.LayoutParams(0,-2,1));
        yoloToggle=button(prefs.getBoolean("yolo_enabled",false)?"暂停":"启动",true);yoloToggle.setTextSize(14);yoloToggle.setOnClickListener(v->toggleYolo());row.addView(yoloToggle);service.addView(row);
        gap(service,10);LinearLayout metrics=horizontal();metrics.setGravity(Gravity.CENTER_VERTICAL);
        yoloPeople=text("—",14,primary,true);metrics.addView(yoloPeople,new LinearLayout.LayoutParams(0,-2,1));yoloMetrics=text("",12,muted,false);metrics.addView(yoloMetrics);service.addView(metrics);divider(service);
        LinearLayout labels=horizontal();labels.setBaselineAligned(false);
        LinearLayout posture=vertical();posture.addView(text("静态姿态",12,muted,false));postureText=text("",18,ink,true);gap(posture,4);posture.addView(postureText);labels.addView(posture,new LinearLayout.LayoutParams(0,-2,1));
        LinearLayout action=vertical();action.setPadding(dp(12),0,0,0);action.addView(text("连续动作",12,muted,false));actionText=text("",18,ink,true);gap(action,4);action.addView(actionText);labels.addView(action,new LinearLayout.LayoutParams(0,-2,1));
        service.addView(labels);content.addView(service);
    }
    private void toggleYolo(){
        if(state.demo){snack("请先在设备页配置真实 YOLO 服务");navigation.setSelectedItemId(R.id.nav_devices);return;}
        String url=prefs.getString("yolo","");
        if(url.isEmpty()){navigation.setSelectedItemId(R.id.nav_devices);snack("填写 YOLO 服务地址后即可启动");return;}
        boolean enabled=!prefs.getBoolean("yolo_enabled",false);prefs.edit().putBoolean("yolo_enabled",enabled).apply();
        startYolo(!enabled);refresh();
    }
    private void pageHeading(String title,String subtitle,String caption){
        content.addView(text(title,22,ink,true));gap(content,4);
        if(!subtitle.isEmpty()){content.addView(text(subtitle,13,muted,false));gap(content,8);}gap(content,8);
    }
    private void recordsPage(){
        JSONArray items=events.all();int count=0;for(int i=0;i<items.length();i++)if(items.optJSONObject(i).optBoolean("alert"))count++;
        LinearLayout head=horizontal();head.setGravity(Gravity.CENTER_VERTICAL);
        head.addView(text("事件记录",22,ink,true),new LinearLayout.LayoutParams(0,-2,1));
        MaterialButton export=new MaterialButton(this,null,com.google.android.material.R.attr.borderlessButtonStyle);
        export.setText("");export.setIconResource(R.drawable.ic_export);export.setIconTint(ColorStateList.valueOf(ink));
        export.setMinimumWidth(dp(48));export.setMinimumHeight(dp(48));export.setMinHeight(dp(48));export.setInsetTop(0);export.setInsetBottom(0);
        export.setContentDescription("导出 JSON 记录");export.setEnabled(items.length()>0);export.setAlpha(items.length()>0?1f:.38f);
        export.setOnClickListener(v->{
            Intent intent=new Intent(Intent.ACTION_CREATE_DOCUMENT).setType("application/json");
            intent.addCategory(Intent.CATEGORY_OPENABLE);intent.putExtra(Intent.EXTRA_TITLE,"云波安视_事件记录.json");
            startActivityForResult(intent,41);
        });head.addView(export);content.addView(head);gap(content,8);
        ChipGroup filters=new ChipGroup(this);filters.setSingleSelection(true);filters.setSelectionRequired(true);
        Chip all=chip("全部 "+items.length(),!alertsOnly,false),alerts=chip("告警 "+count,alertsOnly,true);filters.addView(all);filters.addView(alerts);
        all.setOnClickListener(v->{alertsOnly=false;showPage();animatePage();});alerts.setOnClickListener(v->{alertsOnly=true;showPage();animatePage();});
        content.addView(filters);gap(content,4);
        boolean found=false;
        for(int i=items.length()-1;i>=0;i--){JSONObject item=items.optJSONObject(i);if(item!=null&&(!alertsOnly||item.optBoolean("alert"))){addEvent(item);found=true;}}
        if(!found){
            LinearLayout empty=panel();empty.addView(icon(alertsOnly?R.drawable.ic_alert:R.drawable.ic_records,muted),new LinearLayout.LayoutParams(dp(32),dp(32)));gap(empty,16);
            empty.addView(text(alertsOnly?"暂无告警记录":"连接后自动记录",20,ink,true));gap(empty,8);
            empty.addView(text("连接设备后，可在这里回看状态变化、告警和已阅操作。每条记录都会注明来源。",14,muted,false));gap(empty,12);
            MaterialButton connect=button("连接设备",true);connect.setIconResource(R.drawable.ic_link);connect.setOnClickListener(v->navigation.setSelectedItemId(R.id.nav_devices));empty.addView(connect);content.addView(empty);
            gap(content,20);section("可回看的内容",null,null);
            noteRow(content,R.drawable.ic_radar,"传感器状态变化","雷达模式与识别线索的变化。");
            noteRow(content,R.drawable.ic_alert,"告警与处理过程","区分待处理、已阅与电脑端解除。");
            noteRow(content,R.drawable.ic_records,"数据来源","演示、测试网关和设备记录分别标明。");
        }
    }
    private void devicesPage(){
        pageHeading("连接与设备","","DEVICE CENTER");
        LinearLayout config=vertical();
        wsInput=field(config,"雷达 · WebSocket","ws://电脑IP:8767/ws",prefs.getString("ws",""));
        yoloInput=field(config,"YOLO · 电脑推理服务","http://电脑IP:8765（服务根地址）",prefs.getString("yolo",""));
        aiInput=field(config,"AI 对话 · 电脑工作台（可选）","留空则跟随 YOLO 服务地址",prefs.getString("ai",""));
        rgbInput=field(config,"RGB · JPEG 或 MJPEG（可选）","http://电脑IP:8765/camera/stream",prefs.getString("rgb",""));
        thermalInput=field(config,"热成像 · JSON（可选）","http://电脑IP:8765/thermal/frame",prefs.getString("thermal",""));
        MaterialButton shared=button("使用 YOLO 共享画面",false);shared.setIconResource(R.drawable.ic_camera);
        shared.setOnClickListener(v->{
            if(yoloInput.getText().toString().trim().isEmpty()){focusField(yoloInput);snack("先填写 YOLO 服务根地址");return;}
            if(!validateYolo()){focusField(yoloInput);return;}
            try{rgbInput.setText(YoloConnection.baseUrl(yoloInput.getText().toString())+"/camera/stream");snack("已填入共享画面地址，保存后连接");}catch(Exception ignored){}
        });config.addView(shared);gap(config,8);
        config.addView(text("安卓模拟器可用 10.0.2.2 访问这台电脑。YOLO 需先在电脑启动服务。",12,muted,false));gap(config,8);
        MaterialButton disconnect=button("断开连接",false);disconnect.setTextColor(error);disconnect.setOnClickListener(v->{
            if(state.demo)return;
            events.add("已手动断开设备连接","本机操作",false);
            stopConnection();state.demo=false;state.connected=false;state.clearCurrent();lastRgb=null;state.connection="已手动断开";
            prefs.edit().putBoolean("demo",false).putBoolean("monitoring",false).apply();showPage();snack("已断开，当前数据已清空");
        });disconnect.setEnabled(!state.demo);config.addView(disconnect,new LinearLayout.LayoutParams(-1,dp(48)));content.addView(config);
        gap(content,20);section("现场设置",null,null);
        LinearLayout settings=panel();
        SwitchMaterial awake=new SwitchMaterial(this);awake.setText("监测时保持屏幕常亮");awake.setTextColor(ink);awake.setMinHeight(dp(48));awake.setChecked(prefs.getBoolean("awake",true));themeSwitch(awake);
        awake.setOnCheckedChangeListener((b,on)->{prefs.edit().putBoolean("awake",on).apply();if(on)getWindow().addFlags(128);else getWindow().clearFlags(128);});settings.addView(awake);
        SwitchMaterial vibrate=new SwitchMaterial(this);vibrate.setText("新告警振动提醒");vibrate.setTextColor(ink);vibrate.setMinHeight(dp(48));vibrate.setChecked(prefs.getBoolean("vibrate",true));themeSwitch(vibrate);
        vibrate.setOnCheckedChangeListener((b,on)->prefs.edit().putBoolean("vibrate",on).apply());settings.addView(vibrate);
        gap(settings,8);settings.addView(text("切到后台将暂停监测，返回后重新连接。此版本不提供后台告警服务。",13,muted,false));content.addView(settings);
        gap(content,16);section("头盔硬件",null,null);
        LinearLayout hardware=panel();
        noteRow(hardware,R.drawable.ic_radar,"毫米波雷达","TI IWR1843BOOST");
        noteRow(hardware,R.drawable.ic_camera,"图像采集","ESP32-S3 与 OV2640");
        noteRow(hardware,R.drawable.ic_thermal,"热阵列","MLX90642BCB，原生 32×24");content.addView(hardware);
        gap(content,20);section("演示与接入说明",null,null);
        LinearLayout demo=panel();demo.addView(text("先熟悉操作，再连接设备",18,ink,true));gap(demo,8);
        demo.addView(text("演示热图由程序生成，不代表现场探测结果。真实接入后会清空演示数据。",14,muted,false));gap(demo,12);
        MaterialButton demoButton=button("进入演示模式",false);demoButton.setOnClickListener(v->{persistAlarm();stopConnection();lastRgb=null;state.makeDemo();prefs.edit().putBoolean("demo",true).apply();showPage();snack("已切换为演示数据");});demo.addView(demoButton);
        gap(demo,8);MaterialButton alarm=button("体验演示告警",false);alarm.setTextColor(error);alarm.setOnClickListener(v->{
            if(!state.demo){snack("请先进入演示模式");return;}
            state.alarm=true;state.acknowledged=false;state.status="FALL_PERSON";
            events.add("跌倒告警（演示）","演示",true);vibrate();showPage();
        });demo.addView(alarm);content.addView(demo);
        gap(content,18);content.addView(text("云波安视 1.4\nESP32-S3 采集，电脑推理。AI 对话由电脑工作台代理；多模态融合仍需联调验证，单路线索不等于融合结论。",13,muted,false));
    }
    private void addThermal(int height){
        LinearLayout media=vertical();
        thermal=new ThermalView(this);thermal.setBackground(round(picDark,12));thermal.setClipToOutline(true);
        media.addView(thermal,new LinearLayout.LayoutParams(-1,dp(previewHeight(height))));
        gap(media,8);media.addView(new TemperatureScaleView(this),new LinearLayout.LayoutParams(-1,dp(4)));
        gap(media,6);thermalRange=text("",12,muted,false);media.addView(thermalRange);content.addView(media);
    }
    private TextView evidenceRow(LinearLayout parent,int icon,String title,String hardware){
        LinearLayout row=horizontal();row.setGravity(Gravity.CENTER_VERTICAL);
        ImageView i=new ImageView(this);i.setImageResource(icon);i.setImageTintList(ColorStateList.valueOf(muted));i.setImportantForAccessibility(View.IMPORTANT_FOR_ACCESSIBILITY_NO);
        row.addView(i,new LinearLayout.LayoutParams(dp(26),dp(26)));
        LinearLayout words=vertical();words.setPadding(dp(12),0,0,0);
        LinearLayout heading=horizontal();heading.setGravity(Gravity.CENTER_VERTICAL);
        heading.addView(text(title,15,ink,true),new LinearLayout.LayoutParams(0,-2,1));
        if(getResources().getConfiguration().fontScale<=1.1f&&getResources().getConfiguration().screenWidthDp>=390)heading.addView(text(hardware.split(" · ")[0],12,muted,false));
        else {words.addView(text(hardware,12,muted,false));}
        words.addView(heading,0);TextView value=text("",13,primary,false);gap(words,4);words.addView(value);row.addView(words,new LinearLayout.LayoutParams(0,-2,1));parent.addView(row);return value;
    }
    private void refresh(){
        if(sourceText==null)return;
        long now=SystemClock.elapsedRealtime();
        String connectionLabel=state.connected&&state.radarClock.fresh(now)?"雷达在线 · 数据有效":state.connection;
        if(destination==R.id.nav_vision&&visionTab==2&&!prefs.getString("yolo","").isEmpty())connectionLabel=yoloResult!=null&&yoloResult.valid&&yoloClock.age(now)<=1500?"YOLO 在线 · 视觉数据有效":yoloDetail;
        if(prefs.getString("ws","").isEmpty()&&!state.demo)connectionLabel=yoloResult!=null&&yoloResult.valid&&yoloClock.age(now)<=1500?"YOLO 在线 · 视觉数据有效":"设备服务 · 等待连接";
        connectionLabel=connectionLabel.replace("电脑端雷达服务未启动或端口不可达","雷达服务不可达");
        updateText(sourceText,state.demo?"演示数据 · 未连接设备":(state.testSource||yoloTest?"测试网关 · 非现场数据\n":"")+connectionLabel);
        sourceText.setTextColor(state.demo||state.testSource||yoloTest?warn:state.connected?primary:muted);
        renderAlarm();
        if(navigation!=null){
            boolean pending=state.alarm&&!state.acknowledged;
            BadgeDrawable badge=navigation.getBadge(R.id.nav_monitor);
            if(pending&&badge==null){badge=navigation.getOrCreateBadge(R.id.nav_monitor);badge.setBackgroundColor(error);badge.setVisible(true);}
            else if(!pending&&badge!=null&&badge.isVisible())navigation.removeBadge(R.id.nav_monitor);
        }
        boolean radarFresh=state.radarClock.fresh(now)&&!state.paused;
        if(radarMini!=null){
            updateText(radarMini,state.demo?(state.alarm?"告警示例":"活动示例"):state.paused?"已暂停":radarFresh?MonitorState.label(state.status):"待数据");
            String temperatureLabel=state.demo?"演示矩阵":state.thermalClock.fresh(now)?"矩阵有效":"待数据";
            boolean yf=yoloResult!=null&&yoloResult.valid&&yoloClock.age(now)<=1500;
            updateText(rgbMini,yf?yoloResult.people+" 人":"待数据");
            if(state.thermalClock.fresh(now)&&state.temperatures!=null){float max=-Float.MAX_VALUE;for(float t:state.temperatures)max=Math.max(t,max);temperatureLabel=String.format(Locale.CHINA,"%.1f°C",max);}
            updateText(thermalMini,temperatureLabel);
            radarMini.setTextColor(state.demo||radarFresh?primary:warn);thermalMini.setTextColor(state.demo||state.thermalClock.fresh(now)?primary:warn);rgbMini.setTextColor(yf?primary:warn);
        }
        if(heroTitle!=null){
            if(state.demo){updateText(heroTitle,"疑似有人");updateText(heroDetail,"演示示例：雷达活动线索与热图");updateText(heroMeta,"连接设备后查看现场结果");}
            else if(state.fusionClock.fresh(now)){
                String p=state.presence;
                updateText(heroTitle,p.equals("detected")?"检测到人员":p.equals("suspected")?"疑似有人":p.equals("not_found")?"暂未发现人员":"无法判断");
                updateText(heroDetail,state.fusionDetail);updateText(heroMeta,"网关融合输出 · "+age(state.fusionClock,now)+" · 需现场核验");
            } else {
                updateText(heroTitle,"无法判断");updateText(heroDetail,radarFresh?"已收到雷达线索，等待有效融合结果":"等待有效传感器数据，请检查设备连接");
                updateText(heroMeta,radarFresh?"雷达："+MonitorState.label(state.status)+" · "+age(state.radarClock,now):"旧数据不会作为当前现场状态");
            }
        }
        if(radarText!=null){
            String value=state.paused?"确认后暂停 · 等待电脑端处理":radarFresh?MonitorState.label(state.status)+" · "+age(state.radarClock,now):"等待有效数据 / 已过期";
            if(radarFresh&&Double.isFinite(state.confidence))value+="\n模型置信度 "+Math.round(state.confidence*100)+"% · "+(state.mode.equals("motion")?"运动模式":"呼吸模式");
            updateText(radarText,value);radarText.setTextColor(radarFresh?primary:warn);
        }
        if(thermalText!=null)updateText(thermalText,state.thermalClock.fresh(now)?"温度矩阵有效 · "+age(state.thermalClock,now):"暂无有效矩阵");
        if(rgbText!=null)updateText(rgbText,state.rgbAt>=0&&now-state.rgbAt<=5000?"最近收帧 · "+((now-state.rgbAt)/1000)+" 秒前":"等待新画面");
        if(thermal!=null){
            boolean fresh=state.thermalClock.fresh(now);thermal.frame(state.temperatures,!fresh);
            if(state.temperatures==null)updateText(thermalRange,state.demo?"程序生成的演示热图":state.thermalError);
            else {
                float low=Float.MAX_VALUE,high=-Float.MAX_VALUE;
                for(float t:state.temperatures){low=Math.min(low,t);high=Math.max(high,t);}
                updateText(thermalRange,String.format(Locale.CHINA,"%.1f°C — %.1f°C   ·   %s",low,high,state.demo?"演示热图":fresh?age(state.thermalClock,now):"已过期，保留历史帧"));
            }
        }
        boolean visionFresh=state.visionClock.fresh(now);
        boolean yoloFresh=yoloResult!=null&&yoloResult.valid&&yoloClock.age(now)<=1500;
        if(yoloStatus!=null){
            String label=state.demo?"演示模式 · 未连接 YOLO":yoloFresh?"在线 · "+(yoloTest?"测试输出":"实时识别"):yoloDetail;
            if(yoloResult!=null&&yoloResult.valid&&!yoloFresh)label="结果已过期 · 等待新画面";
            updateText(yoloStatus,label);yoloStatus.setTextColor(yoloFresh?primary:muted);
            updateText(yoloPeople,yoloFresh?yoloResult.people+" 人":"人数 —");yoloPeople.setTextColor(yoloFresh?primary:muted);
            updateText(yoloMetrics,yoloFresh?String.format(Locale.CHINA,"%.1f FPS / %.0f ms",yoloResult.fps,yoloResult.processingMs):"等待有效数据");
            updateText(yoloToggle,prefs.getString("yolo","").isEmpty()?"配置":prefs.getBoolean("yolo_enabled",false)?"暂停":"启动");
        }
        if(postureText!=null)updateText(postureText,yoloFresh?yoloResult.posture:"等待有效姿态");
        if(actionText!=null)updateText(actionText,yoloFresh?yoloResult.action:"等待连续画面");
        if(visionText!=null)updateText(visionText,yoloFresh?"YOLO · "+yoloResult.posture+" / "+yoloResult.action:visionFresh?"视觉网关 · "+state.posture+" / "+state.action:"等待有效视觉输出");
        if(rgb!=null){
            boolean fresh=state.rgbAt>=0&&now-state.rgbAt<=5000;
            if(rgb.getTag()!=lastRgb){rgb.setImageBitmap(lastRgb);rgb.setTag(lastRgb);}
            float alpha=fresh?1f:.35f;if(rgb.getAlpha()!=alpha)rgb.setAlpha(alpha);
            boolean waiting=lastRgb==null;
            rgbPlaceholder.setVisibility(waiting?View.VISIBLE:View.GONE);
            if(feedText!=null)feedText.setVisibility(waiting?View.GONE:View.VISIBLE);
            if(rgbHint!=null)updateText(rgbHint,waiting&&!state.rgbError.isEmpty()?state.rgbError:"请检查摄像头或共享画面服务");
            if(feedText!=null)updateText(feedText,fresh?"最近收帧不足 5 秒 · 采集时刻以设备为准":"画面已过期 · 历史帧仅供参考");
        }
    }
    private boolean alarmRendered, ackRendered;
    private void renderAlarm(){
        if(!state.alarm){if(alertBox.getChildCount()>0)alertBox.removeAllViews();alarmRendered=false;return;}
        if(alarmRendered&&ackRendered==state.acknowledged&&alertBox.getChildCount()>0)return;
        alarmRendered=true;ackRendered=state.acknowledged;alertBox.removeAllViews();
        boolean monitor=destination==R.id.nav_monitor,ack=state.acknowledged;
        String name=(state.demo?"演示告警":state.alarmTest?"测试告警":"雷达告警")+" · "+(ack?"已阅":"待处理");
        int tint=ack?muted:error;
        gap(alertBox,4);
        if(monitor){
            LinearLayout banner=horizontal();banner.setGravity(Gravity.CENTER_VERTICAL);banner.setPadding(dp(12),dp(8),dp(10),dp(8));
            banner.setBackground(round(ack?neutralChipBg:0xffFCEBED,12));
            banner.addView(icon(R.drawable.ic_alert,tint),new LinearLayout.LayoutParams(dp(22),dp(22)));
            LinearLayout words=vertical();words.setPadding(dp(10),0,dp(4),0);
            words.addView(text(name,14,ack?ink:error,true));
            words.addView(text("电脑端解除",12,ack?muted:0xff8F4B50,false));banner.addView(words,new LinearLayout.LayoutParams(0,-2,1));
            MaterialButton action=button(ack?(state.demo?"结束演示":"处理说明"):"我已查看",false);action.setTextSize(12);
            action.setTextColor(ack?ink:error);action.setIconTint(ColorStateList.valueOf(ack?ink:error));
            if(ack)action.setIconResource(R.drawable.ic_chevron);
            action.setPadding(dp(4),0,dp(4),0);
            action.setOnClickListener(v->{
                if(state.acknowledged&&state.demo){state.alarm=false;state.acknowledged=false;state.status="ACTIVE_PERSON";showPage();return;}
                if(state.acknowledged){
                    new com.google.android.material.dialog.MaterialAlertDialogBuilder(this)
                        .setTitle("雷达告警仍保留")
                        .setMessage("已记录查看，尚未解除告警。请先核验现场情况，再到电脑端雷达监测页面解除告警并恢复检测。\n\n切换页面、断开连接或数据过期，都不会解除这次告警。")
                        .setPositiveButton("知道了",(dialog,which)->dialog.dismiss())
                        .setNeutralButton("查看告警记录",(dialog,which)->{alertsOnly=true;navigation.setSelectedItemId(R.id.nav_records);})
                        .show();return;
                }
                state.acknowledged=true;persistAlarm();events.add("操作员已查看告警",source(),true);renderRecent();renderAlarm();snack("已记录查看；告警仍需在电脑端处理");
            });banner.addView(action);alertBox.addView(banner);
        }else{
            LinearLayout banner=horizontal();banner.setGravity(Gravity.CENTER_VERTICAL);banner.setPadding(dp(12),dp(10),dp(12),dp(10));
            banner.setBackground(round(ack?neutralChipBg:0xffFCEBED,12));banner.setMinimumHeight(dp(40));
            banner.addView(icon(R.drawable.ic_alert,tint),new LinearLayout.LayoutParams(dp(16),dp(16)));
            TextView line=text(ack?name+" · 电脑端解除":name,13,ack?ink:error,ack?false:true);line.setPadding(dp(8),0,0,0);
            banner.addView(line,new LinearLayout.LayoutParams(0,-2,1));
            banner.addView(icon(R.drawable.ic_chevron,tint),new LinearLayout.LayoutParams(dp(16),dp(16)));
            touchFeedback(banner);
            banner.setContentDescription(name+"，点击回到监测页查看处理说明");
            banner.setOnClickListener(v->navigation.setSelectedItemId(R.id.nav_monitor));
            alertBox.addView(banner);
        }
        gap(alertBox,4);
    }
    private boolean isNight(){return (getResources().getConfiguration().uiMode&48)==32;}
    private void saveAndConnect(){
        String ws=wsInput.getText().toString().trim(),color=rgbInput.getText().toString().trim(),heat=thermalInput.getText().toString().trim(),yolo=yoloInput.getText().toString().trim(),ai=aiInput.getText().toString().trim();
        boolean wsValid=validateField(wsInput,true),rgbValid=validateField(rgbInput,false),heatValid=validateField(thermalInput,false),yoloValid=validateYolo(),aiValid=validateAi();
        if(ws.isEmpty()&&color.isEmpty()&&heat.isEmpty()&&yolo.isEmpty()&&ai.isEmpty()){
            ((TextInputLayout)wsInput.getTag()).setError("请至少填写一路数据地址或 AI 服务地址");focusField(wsInput);return;
        }
        if(!wsValid||!rgbValid||!heatValid||!yoloValid||!aiValid){focusField(!wsValid?wsInput:!aiValid?aiInput:!yoloValid?yoloInput:!rgbValid?rgbInput:thermalInput);return;}
        if(ws.isEmpty()&&color.isEmpty()&&heat.isEmpty()&&yolo.isEmpty()){
            prefs.edit().putString("ai",ai).apply();
            snack(state.demo?"AI 服务地址已保存；未填写设备地址，继续使用演示数据":"AI 服务地址已保存");
            navigation.setSelectedItemId(R.id.nav_assistant);return;
        }
        prefs.edit().putString("ws",ws).putString("rgb",color).putString("thermal",heat).putString("yolo",yolo).putString("ai",ai)
            .putBoolean("demo",false).putBoolean("monitoring",true).apply();
        stopConnection();state.demo=false;state.testSource=false;state.clearCurrent();lastRgb=null;
        state.alarm=prefs.getBoolean("live_alarm",false);state.acknowledged=prefs.getBoolean("live_ack",false);
        state.alarmTest=prefs.getBoolean("live_alarm_test",false);
        state.thermalError=heat.isEmpty()?"未配置热成像地址":"正在读取温度矩阵…";
        state.rgbError=color.isEmpty()?"未配置 RGB 地址":"正在连接相机…";
        events.add("已启动设备连接","本机操作",false);connect();navigation.setSelectedItemId(R.id.nav_monitor);
        snack("连接配置已保存");
    }
    private boolean validateYolo(){
        String value=yoloInput.getText().toString().trim();TextInputLayout wrap=(TextInputLayout)yoloInput.getTag();
        if(value.isEmpty()){wrap.setError(null);return true;}
        try{YoloConnection.baseUrl(value);wrap.setError(null);return true;}
        catch(Exception e){wrap.setError(e.getMessage());return false;}
    }
    private boolean validateAi(){
        String value=aiInput.getText().toString().trim();TextInputLayout wrap=(TextInputLayout)aiInput.getTag();
        if(value.isEmpty()){wrap.setError(null);return true;}
        try{YoloConnection.baseUrl(value);wrap.setError(null);return true;}
        catch(Exception e){wrap.setError("填写电脑工作台根地址，例如 http://电脑IP:8765");return false;}
    }
    private void connect(){
        stopConnection();final int token=generation;
        connection=new HelmetConnection(new HelmetConnection.Listener(){
            private final java.util.concurrent.atomic.AtomicReference<Bitmap> pendingImage=new java.util.concurrent.atomic.AtomicReference<>();
            private final java.util.concurrent.atomic.AtomicBoolean imageScheduled=new java.util.concurrent.atomic.AtomicBoolean();
            private void ui(Runnable task){handler.post(()->{if(foreground&&token==generation)task.run();});}
            @Override public void connection(boolean on,String detail){ui(()->{state.connected=on;state.connection=detail;refresh();});}
            @Override public void packet(JSONObject packet){ui(()->{
                try{
                    boolean before=state.alarm;String event=state.apply(packet,SystemClock.elapsedRealtime());
                    if(event!=null){events.add(event,source(),state.alarm);if(destination==R.id.nav_records)showPage();else renderRecent();}
                    persistAlarm();if(!before&&state.alarm)vibrate();refresh();
                }catch(Exception e){
                    long now=SystemClock.elapsedRealtime();
                    if(now-lastMalformed>10000){events.add("拒绝无效数据："+e.getMessage(),"协议校验",false);lastMalformed=now;}
                }
            });}
            @Override public void thermalError(String detail){ui(()->{state.thermalError=detail;refresh();});}
            @Override public void image(Bitmap frame){
                pendingImage.set(frame);
                if(imageScheduled.compareAndSet(false,true))handler.post(()->{
                    Bitmap latest=pendingImage.getAndSet(null);imageScheduled.set(false);
                    if(foreground&&token==generation&&latest!=null){lastRgb=latest;state.rgbAt=SystemClock.elapsedRealtime();state.rgbError="";refresh();}
                });
            }
            @Override public void rgbError(String detail){ui(()->{state.rgbError=detail;refresh();});}
        });
        connection.start(prefs.getString("ws",""),prefs.getString("rgb",""),prefs.getString("thermal",""));
        startYolo(false);
    }
    private void stopConnection(){
        generation++;if(connection!=null){connection.close();connection=null;}
        if(yoloConnection!=null){yoloConnection.close();yoloConnection=null;}
        yoloResult=null;yoloClock.clear();yoloTest=false;
    }
    private int yoloGeneration;
    private void startYolo(boolean sendStop){
        if(yoloConnection!=null){yoloConnection.close();yoloConnection=null;}
        final int token=++yoloGeneration;final int session=generation;yoloResult=null;yoloClock.clear();yoloTest=false;
        String address=prefs.getString("yolo","");boolean enabled=prefs.getBoolean("yolo_enabled",false);
        yoloDetail=address.isEmpty()?"未配置 YOLO 地址":enabled?"正在连接 YOLO…":"已配置 · 点启动开始识别";
        if(address.isEmpty()||(!enabled&&!sendStop))return;
        yoloConnection=new YoloConnection(new YoloConnection.Listener(){
            @Override public void result(JSONObject data){handler.post(()->{
                if(!foreground||session!=generation||token!=yoloGeneration)return;
                try{YoloResult next=YoloResult.parse(data);yoloResult=next;yoloDetail=next.detail;yoloTest|=next.test;
                    if(next.valid)yoloClock.accept(SystemClock.elapsedRealtime(),next.sourceAge);else yoloClock.clear();
                }catch(Exception e){yoloResult=null;yoloClock.clear();yoloDetail="YOLO 数据格式无效";}
                refresh();
            });}
            @Override public void error(String detail){handler.post(()->{
                if(!foreground||session!=generation||token!=yoloGeneration)return;
                yoloResult=null;yoloClock.clear();yoloDetail="YOLO 未连接 · 检查电脑服务";refresh();
            });}
        });
        yoloConnection.start(address,enabled);
    }
    private void persistAlarm(){if(!state.demo)prefs.edit().putBoolean("live_alarm",state.alarm).putBoolean("live_ack",state.acknowledged).putBoolean("live_alarm_test",state.alarmTest).apply();}
    private String source(){return state.demo?"演示":state.testSource?"测试网关":"设备数据";}
    private String age(EvidenceClock clock,long now){long age=clock.age(now);return age==Long.MAX_VALUE?"尚无数据":age<1000?"刚刚更新":String.format(Locale.CHINA,"%.1f 秒前",age/1000.0);}
    private void vibrate(){if(prefs.getBoolean("vibrate",true)){android.os.Vibrator v=(android.os.Vibrator)getSystemService(VIBRATOR_SERVICE);if(v!=null&&v.hasVibrator())v.vibrate(VibrationEffect.createOneShot(250,VibrationEffect.DEFAULT_AMPLITUDE));}}
    private void addEvent(JSONObject item){
        addEventTo(content,item);
    }
    private void renderRecent(){
        if(recentEvents==null)return;recentEvents.removeAllViews();JSONArray all=events.all();
        if(all.length()==0){LinearLayout empty=vertical();noteRow(empty,R.drawable.ic_records,"等待第一条记录","连接后，状态变化与处理过程会自动记录。");
            MaterialButton connect=button("连接设备",false);connect.setOnClickListener(v->navigation.setSelectedItemId(R.id.nav_devices));empty.addView(connect);recentEvents.addView(empty);}
        else for(int i=all.length()-1;i>=Math.max(0,all.length()-2);i--)addEventTo(recentEvents,all.optJSONObject(i));
    }
    private void addEventTo(LinearLayout parent,JSONObject item){
        if(item==null)return;
        boolean alert=item.optBoolean("alert");
        LinearLayout card=horizontal();card.setPadding(dp(12),dp(10),dp(12),dp(10));card.setBackground(round(surface,12));
        View bar=new View(this);bar.setBackground(round(alert?error:0xffB7C3C8,2));
        card.addView(bar,new LinearLayout.LayoutParams(dp(3),-1));
        LinearLayout words=vertical();words.setPadding(dp(10),0,0,0);
        words.addView(text(item.optString("title"),15,alert?error:ink,true));gap(words,3);
        LinearLayout meta=horizontal();meta.setGravity(Gravity.CENTER_VERTICAL);meta.addView(text(relTime(item.optString("time")),12,muted,false),new LinearLayout.LayoutParams(0,-2,1));
        meta.addView(pill(item.optString("source"),muted,neutralChipBg));
        words.addView(meta);card.addView(words,new LinearLayout.LayoutParams(0,-2,1));
        LinearLayout.LayoutParams cardLp=new LinearLayout.LayoutParams(-1,-2);cardLp.bottomMargin=dp(8);
        parent.addView(card,cardLp);
    }
    private String relTime(String stored){
        try{
            java.text.SimpleDateFormat parse=new java.text.SimpleDateFormat("yyyy-MM-dd HH:mm:ss",Locale.CHINA);
            java.util.Date date=parse.parse(stored);
            java.util.Calendar nowC=java.util.Calendar.getInstance(),then=java.util.Calendar.getInstance();
            nowC.setTime(new java.util.Date());then.setTime(date);
            if(nowC.get(java.util.Calendar.YEAR)!=then.get(java.util.Calendar.YEAR))return stored;
            String hm=new java.text.SimpleDateFormat("HH:mm",Locale.CHINA).format(date);
            int dayDiff=nowC.get(java.util.Calendar.DAY_OF_YEAR)-then.get(java.util.Calendar.DAY_OF_YEAR);
            if(dayDiff==0)return "今天 "+hm;
            if(dayDiff==1)return "昨天 "+hm;
            return new java.text.SimpleDateFormat("MM-dd HH:mm",Locale.CHINA).format(date);
        }catch(Exception e){return stored;}
    }
    @Override protected void onActivityResult(int request,int result,Intent data){
        super.onActivityResult(request,result,data);
        if(request==41&&result==Activity.RESULT_OK&&data!=null){
            try(var out=getContentResolver().openOutputStream(data.getData())){
                if(out==null)throw new java.io.IOException();out.write(events.export().getBytes(java.nio.charset.StandardCharsets.UTF_8));snack("记录已导出");
            }catch(Exception e){snack("导出失败，请重新选择保存位置");}
        }
    }
    private TextInputEditText field(LinearLayout p,String label,String hint,String value){
        TextInputLayout wrap=new TextInputLayout(this,null,com.google.android.material.R.attr.textInputOutlinedStyle);
        wrap.setHint(label);wrap.setHelperText(value.isEmpty()||label.startsWith("雷达")||label.startsWith("YOLO")?hint:null);wrap.setBoxBackgroundMode(TextInputLayout.BOX_BACKGROUND_OUTLINE);
        wrap.setBoxCornerRadii(dp(12),dp(12),dp(12),dp(12));wrap.setBoxStrokeColor(ink);wrap.setHintTextColor(ColorStateList.valueOf(muted));
        wrap.setHelperTextColor(ColorStateList.valueOf(muted));
        TextInputEditText edit=new TextInputEditText(wrap.getContext());edit.setTextSize(14);edit.setTextColor(ink);edit.setText(value);
        edit.setInputType(android.text.InputType.TYPE_CLASS_TEXT|android.text.InputType.TYPE_TEXT_VARIATION_URI);
        edit.setSingleLine(true);edit.setMinHeight(dp(54));edit.setTag(wrap);wrap.addView(edit);p.addView(wrap,new LinearLayout.LayoutParams(-1,-2));gap(p,12);
        boolean websocket=hint.startsWith("ws:");
        edit.setOnFocusChangeListener((v,focused)->{if(!focused)validateField(edit,websocket);});
        edit.addTextChangedListener(new android.text.TextWatcher(){
            @Override public void beforeTextChanged(CharSequence s,int start,int count,int after){}
            @Override public void onTextChanged(CharSequence s,int start,int before,int count){wrap.setError(null);}
            @Override public void afterTextChanged(android.text.Editable text){}
        });return edit;
    }
    private boolean validateField(TextInputEditText input,boolean websocket){
        TextInputLayout wrap=(TextInputLayout)input.getTag();String value=input.getText().toString().trim();
        if(value.isEmpty()){wrap.setError(null);return true;}
        try{HelmetConnection.validate(value,websocket);wrap.setError(null);return true;}
        catch(Exception e){wrap.setError(websocket?"使用 ws:// 或 wss://，并填写有效主机地址":"使用 http:// 或 https://，并填写有效主机地址");return false;}
    }
    private void focusField(TextInputEditText input){
        input.requestFocus();scroll.post(()->{
            android.graphics.Rect bounds=new android.graphics.Rect();View wrapper=(View)input.getTag();wrapper.getDrawingRect(bounds);content.offsetDescendantRectToMyCoords(wrapper,bounds);
            int top=Math.max(0,bounds.top-dp(12));if(ValueAnimator.areAnimatorsEnabled())scroll.smoothScrollTo(0,top);else scroll.scrollTo(0,top);
        });
    }
    private void themeSwitch(SwitchMaterial toggle){
        int[][] states={new int[]{android.R.attr.state_checked},new int[]{}};
        toggle.setThumbTintList(new ColorStateList(states,new int[]{ink,muted}));toggle.setTrackTintList(new ColorStateList(states,new int[]{neutralChipBg,line}));
    }
    private TextView miniChannel(LinearLayout parent,int drawable,String label){
        LinearLayout channel=vertical();channel.setPadding(dp(12),dp(12),dp(8),dp(12));
        LinearLayout heading=horizontal();heading.setGravity(Gravity.CENTER_VERTICAL);heading.addView(icon(drawable,muted),new LinearLayout.LayoutParams(dp(16),dp(16)));
        TextView name=text(label,12,muted,false);name.setPadding(dp(4),0,0,0);heading.addView(name);channel.addView(heading);gap(channel,4);
        TextView value=text("",14,primary,true);channel.addView(value);parent.addView(channel,new LinearLayout.LayoutParams(0,-2,1));return value;
    }
    private void noteRow(LinearLayout parent,int drawable,String title,String detail){
        LinearLayout row=horizontal();row.setGravity(Gravity.TOP);row.setPadding(0,dp(10),0,dp(10));
        row.addView(icon(drawable,muted),new LinearLayout.LayoutParams(dp(24),dp(24)));
        LinearLayout words=vertical();words.setPadding(dp(12),0,0,0);words.addView(text(title,16,ink,true));gap(words,4);words.addView(text(detail,14,muted,false));
        row.addView(words,new LinearLayout.LayoutParams(0,-2,1));parent.addView(row);
    }
    private ImageView icon(int drawable,int tint){ImageView icon=new ImageView(this);icon.setImageResource(drawable);icon.setImageTintList(ColorStateList.valueOf(tint));icon.setImportantForAccessibility(View.IMPORTANT_FOR_ACCESSIBILITY_NO);return icon;}
    private TextView pill(String label,int color,int background){TextView t=text(label,11,color,true);t.setPadding(dp(7),dp(2),dp(7),dp(2));t.setBackground(round(background,8));return t;}
    private void animatePage(){
        content.animate().cancel();content.setAlpha(1f);
        if(state.alarm||!ValueAnimator.areAnimatorsEnabled())return;
        content.setAlpha(.65f);content.animate().alpha(1f).setDuration(160).setInterpolator(new android.view.animation.DecelerateInterpolator(2)).start();
    }
    private void updateText(TextView view,CharSequence value){
        if(!android.text.TextUtils.equals(view.getText(),value))view.setText(value);
    }
    private void touchFeedback(View view){
        var attrs=obtainStyledAttributes(new int[]{android.R.attr.selectableItemBackground});
        view.setForeground(attrs.getDrawable(0));attrs.recycle();
    }
    private int previewHeight(int desired){int available=getResources().getConfiguration().screenHeightDp;return available<500?Math.min(desired,Math.max(112,available-220)):desired;}
    private Chip chip(String label,boolean checked,boolean alertStyle){Chip c=new Chip(this);c.setId(View.generateViewId());c.setText(label);c.setCheckable(true);c.setChecked(checked);c.setEnsureMinTouchTargetSize(true);c.setMinHeight(dp(48));c.setTextColor(checked?(alertStyle?error:ink):muted);c.setChipBackgroundColor(ColorStateList.valueOf(checked?(alertStyle?0xffFCEBED:neutralChipBg):surface));c.setChipStrokeWidth(dp(1));c.setChipStrokeColor(ColorStateList.valueOf(alertStyle&&checked?0xffF2C9CD:line));return c;}
    private void section(String title,String action,Runnable handler){
        LinearLayout row=horizontal();row.setGravity(Gravity.CENTER_VERTICAL);row.addView(text(title,17,ink,true),new LinearLayout.LayoutParams(0,-2,1));
        if(action!=null){MaterialButton b=button(action,false);b.setOnClickListener(v->handler.run());row.addView(b);}else row.setMinimumHeight(dp(42));content.addView(row);gap(content,8);
    }
    private MaterialButton button(String title,boolean filled){
        MaterialButton b=new MaterialButton(this,null,filled?com.google.android.material.R.attr.materialButtonStyle:com.google.android.material.R.attr.borderlessButtonStyle);
        b.setText(title);b.setTextSize(14);b.setAllCaps(false);b.setMinHeight(dp(48));b.setMinimumHeight(dp(48));b.setCornerRadius(dp(12));b.setIconPadding(dp(8));b.setIconGravity(MaterialButton.ICON_GRAVITY_TEXT_START);b.setInsetTop(0);b.setInsetBottom(0);
        b.setTextColor(filled?0xffFFFFFF:ink);b.setIconTint(ColorStateList.valueOf(filled?0xffFFFFFF:ink));
        if(filled)b.setBackgroundTintList(ColorStateList.valueOf(ink));return b;
    }
    private LinearLayout panel(){LinearLayout v=vertical();v.setPadding(dp(16),dp(16),dp(16),dp(16));v.setBackground(round(surface,12));return v;}
    private LinearLayout vertical(){LinearLayout v=new LinearLayout(this);v.setOrientation(LinearLayout.VERTICAL);return v;}
    private LinearLayout horizontal(){LinearLayout v=new LinearLayout(this);v.setOrientation(LinearLayout.HORIZONTAL);return v;}
    private TextView text(String value,int sp,int color,boolean bold){TextView t=new TextView(this);t.setText(value);t.setTextSize(sp);t.setTextColor(color);t.setLineSpacing(dp(2),1);if(bold)t.setTypeface(Typeface.create("sans-serif-medium",Typeface.NORMAL));return t;}
    private GradientDrawable outline(int color,int radius,int stroke){GradientDrawable d=round(color,radius);d.setStroke(dp(1),stroke);return d;}
    private GradientDrawable round(int color,int radius){GradientDrawable d=new GradientDrawable();d.setColor(color);d.setCornerRadius(dp(radius));return d;}
    private void gap(LinearLayout parent,int height){parent.addView(new View(this),new LinearLayout.LayoutParams(1,dp(height)));}
    private void divider(LinearLayout parent){gap(parent,10);View v=new View(this);v.setBackgroundColor(line);parent.addView(v,new LinearLayout.LayoutParams(-1,dp(1)));gap(parent,10);}
    private int dp(float value){return Math.round(getResources().getDisplayMetrics().density*value);}
    private void snack(String message){Snackbar.make(root,message,Snackbar.LENGTH_LONG).setAnchorView(destination==R.id.nav_assistant&&chatComposer!=null?chatComposer:navigation).show();}
}
